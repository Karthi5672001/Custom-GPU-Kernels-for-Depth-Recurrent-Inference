"""Triton kernel for the message-gate up projection and mix.

For each ``(token, stream, hidden chunk)`` program this computes a chunk
of ``Fz`` and ``Gz`` (rank-blocked over the 64-wide bottleneck), applies
the epilogue ``kappa = 1 - tanh(Fz)``, ``gamma = tanh(Gz)`` and
``mixed = kappa * x + gamma * m`` in registers, and stores only
``mixed``.  ``kappa``/``gamma`` are never materialised in production
mode; debug mode may also return ``forget_raw``, ``gain_raw``, ``kappa``
and ``gamma``.  Generic over stream count (1 = single gate, 3 = grouped
Q/K/V path).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from loop.contract import CONTRACT

_ALLOWED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)

_HIDDEN_SIZE = CONTRACT.hidden_size
_GATE_RANK = CONTRACT.gate_rank
_MAX_STREAMS = 8
_BLOCK_CHUNK = 256
_BLOCK_RANK = 32
_NUM_WARPS = 8


@triton.jit
def _message_gate_up_mix_kernel(
    x_ptr,
    m_ptr,
    z_ptr,
    f_ptr,
    g_ptr,
    mixed_ptr,
    forget_ptr,
    gain_ptr,
    kappa_ptr,
    gamma_ptr,
    stride_x_token,
    stride_m_token,
    stride_m_stream,
    stride_f_stream,
    stride_f_row,
    stride_g_stream,
    stride_g_row,
    stride_z_row,
    stride_mixed_row,
    stride_debug_row,
    HIDDEN_SIZE: tl.constexpr,
    GATE_RANK: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    BLOCK_CHUNK: tl.constexpr,
    BLOCK_RANK: tl.constexpr,
    RETURN_DEBUG: tl.constexpr,
):
    row = tl.program_id(axis=0)
    chunk_idx = tl.program_id(axis=1)
    token = row // NUM_STREAMS
    stream = row % NUM_STREAMS

    chunk_offsets = chunk_idx * BLOCK_CHUNK + tl.arange(0, BLOCK_CHUNK)
    chunk_mask = chunk_offsets < HIDDEN_SIZE

    forget_acc = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)
    gain_acc = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)

    for rank_start in range(0, GATE_RANK, BLOCK_RANK):
        rank_offsets = rank_start + tl.arange(0, BLOCK_RANK)
        rank_mask = rank_offsets < GATE_RANK

        z_values = tl.load(
            z_ptr + row * stride_z_row + rank_offsets,
            mask=rank_mask,
            other=0.0,
        ).to(tl.float32)

        f_tile = tl.load(
            f_ptr
            + stream * stride_f_stream
            + chunk_offsets[:, None] * stride_f_row
            + rank_offsets[None, :],
            mask=chunk_mask[:, None] & rank_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        forget_acc += tl.sum(f_tile * z_values[None, :], axis=1)

        g_tile = tl.load(
            g_ptr
            + stream * stride_g_stream
            + chunk_offsets[:, None] * stride_g_row
            + rank_offsets[None, :],
            mask=chunk_mask[:, None] & rank_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        gain_acc += tl.sum(g_tile * z_values[None, :], axis=1)

    kappa = 1.0 - _tanh(forget_acc)
    gamma = _tanh(gain_acc)

    x_values = tl.load(
        x_ptr + token * stride_x_token + chunk_offsets,
        mask=chunk_mask,
        other=0.0,
    ).to(tl.float32)
    m_values = tl.load(
        m_ptr
        + token * stride_m_token
        + stream * stride_m_stream
        + chunk_offsets,
        mask=chunk_mask,
        other=0.0,
    ).to(tl.float32)

    mixed = kappa * x_values + gamma * m_values

    tl.store(
        mixed_ptr + row * stride_mixed_row + chunk_offsets,
        mixed,
        mask=chunk_mask,
    )

    if RETURN_DEBUG:
        tl.store(
            forget_ptr + row * stride_debug_row + chunk_offsets,
            forget_acc,
            mask=chunk_mask,
        )
        tl.store(
            gain_ptr + row * stride_debug_row + chunk_offsets,
            gain_acc,
            mask=chunk_mask,
        )
        tl.store(
            kappa_ptr + row * stride_debug_row + chunk_offsets,
            kappa,
            mask=chunk_mask,
        )
        tl.store(
            gamma_ptr + row * stride_debug_row + chunk_offsets,
            gamma,
            mask=chunk_mask,
        )


@triton.jit
def _tanh(values):
    # Algebraic identity in FP32.  Clamping to [-20, 20] is exact in FP32
    # (tanh(20) rounds to 1.0) and keeps exp() away from overflow.
    clamped = tl.minimum(tl.maximum(values, -20.0), 20.0)
    exp_neg2x = tl.exp(-2.0 * clamped)
    return (1.0 - exp_neg2x) / (1.0 + exp_neg2x)


def _launch_up(
    x,
    messages,
    z,
    forget_weight,
    gain_weight,
    num_streams,
    return_debug,
):
    num_tokens = x.shape[0]
    rows = num_tokens * num_streams

    mixed = torch.empty(
        (rows, _HIDDEN_SIZE), device=x.device, dtype=x.dtype
    )
    if return_debug:
        forget_raw = torch.empty(
            (rows, _HIDDEN_SIZE), device=x.device, dtype=torch.float32
        )
        gain_raw = torch.empty_like(forget_raw)
        kappa = torch.empty_like(forget_raw)
        gamma = torch.empty_like(forget_raw)
    else:
        forget_raw = gain_raw = kappa = gamma = mixed

    grid = (
        rows,
        triton.cdiv(_HIDDEN_SIZE, _BLOCK_CHUNK),
    )
    _message_gate_up_mix_kernel[grid](
        x,
        messages,
        z,
        forget_weight,
        gain_weight,
        mixed,
        forget_raw,
        gain_raw,
        kappa,
        gamma,
        x.stride(0),
        messages.stride(0),
        messages.stride(1) if messages.ndim == 3 else 0,
        forget_weight.stride(0) if forget_weight.ndim == 3 else 0,
        forget_weight.stride(-2),
        gain_weight.stride(0) if gain_weight.ndim == 3 else 0,
        gain_weight.stride(-2),
        z.stride(0),
        mixed.stride(0),
        forget_raw.stride(0) if return_debug else 1,
        HIDDEN_SIZE=_HIDDEN_SIZE,
        GATE_RANK=_GATE_RANK,
        NUM_STREAMS=num_streams,
        BLOCK_CHUNK=_BLOCK_CHUNK,
        BLOCK_RANK=_BLOCK_RANK,
        RETURN_DEBUG=return_debug,
        num_warps=_NUM_WARPS,
    )
    return mixed, forget_raw, gain_raw, kappa, gamma


def message_gate_up_mix(
    current_mix: torch.Tensor,
    message: torch.Tensor,
    z: torch.Tensor,
    forget_weight: torch.Tensor,
    gain_weight: torch.Tensor,
    *,
    return_debug: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Triton gate up projection + mix for one gate.

    ``x, m: [T, 2304]``, ``z: [T, 64]``, ``F, G: [2304, 64]`` (no bias).
    Returns ``mixed: [T, 2304]`` input dtype, or in debug mode
    ``(mixed, forget_raw, gain_raw, kappa, gamma)`` with FP32 ``[T, 2304]``
    debug tensors.  Production mode does not materialise kappa/gamma.
    """
    _validate_single(current_mix, message, z, forget_weight, gain_weight)
    mixed, forget_raw, gain_raw, kappa, gamma = _launch_up(
        current_mix,
        message,
        z,
        forget_weight,
        gain_weight,
        1,
        return_debug,
    )
    if return_debug:
        return mixed, forget_raw, gain_raw, kappa, gamma
    return mixed


def grouped_message_gate_up_mix(
    current_mix: torch.Tensor,
    messages: torch.Tensor,
    z: torch.Tensor,
    forget_weights: torch.Tensor,
    gain_weights: torch.Tensor,
    *,
    return_debug: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Batched up projection + mix: ``messages [T,S,D]``, ``z [T,S,64]``,
    ``F/G [S,D,64]`` -> ``mixed [T,S,D]`` (debug adds FP32 ``[T,S,D]``)."""
    _validate_grouped(
        current_mix, messages, z, forget_weights, gain_weights
    )
    num_streams = messages.shape[1]
    num_tokens = current_mix.shape[0]
    mixed, forget_raw, gain_raw, kappa, gamma = _launch_up(
        current_mix,
        messages,
        z.view(num_tokens * num_streams, _GATE_RANK),
        forget_weights,
        gain_weights,
        num_streams,
        return_debug,
    )
    shape = (num_tokens, num_streams, _HIDDEN_SIZE)
    mixed = mixed.view(shape)
    if return_debug:
        return (
            mixed,
            forget_raw.view(shape),
            gain_raw.view(shape),
            kappa.view(shape),
            gamma.view(shape),
        )
    return mixed


def _validate_common(tensors):
    for name, tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor")
        if tensor.dtype not in _ALLOWED_DTYPES:
            raise TypeError(
                f"{name} must use FP16, BF16 or FP32, "
                f"received {tensor.dtype}"
            )
        if tensor.stride(-1) != 1:
            raise ValueError(
                f"{name} must be contiguous along its last dimension"
            )


def _check_same_dtype_device(name, tensor, reference):
    if tensor.dtype != reference.dtype:
        raise TypeError(f"{name} must use the same dtype as current_mix")
    if tensor.device != reference.device:
        raise ValueError(f"{name} and current_mix must be on the same device")


def _check_device(name, tensor, reference):
    # z may be FP32 (down-kernel output) or the input dtype; device must match.
    if tensor.device != reference.device:
        raise ValueError(f"{name} and current_mix must be on the same device")


def _validate_single(x, m, z, forget, gain):
    _validate_common(
        (
            ("current_mix", x),
            ("message", m),
            ("z", z),
            ("forget_weight", forget),
            ("gain_weight", gain),
        )
    )
    if x.ndim != 2 or x.shape[1] != _HIDDEN_SIZE or x.shape[0] <= 0:
        raise ValueError("current_mix must have shape [T, 2304] with T > 0")
    if m.shape != x.shape:
        raise ValueError("message must match current_mix shape")
    if tuple(z.shape) != (x.shape[0], _GATE_RANK):
        raise ValueError(
            f"z must have shape [T, {_GATE_RANK}], received {tuple(z.shape)}"
        )
    for name, weight in (("forget_weight", forget), ("gain_weight", gain)):
        if tuple(weight.shape) != (_HIDDEN_SIZE, _GATE_RANK):
            raise ValueError(
                f"{name} must have shape [{_HIDDEN_SIZE}, {_GATE_RANK}] "
                f"(no bias), received {tuple(weight.shape)}"
            )
        _check_same_dtype_device(name, weight, x)
    _check_same_dtype_device("message", m, x)
    _check_device("z", z, x)


def _validate_grouped(x, messages, z, forget_weights, gain_weights):
    _validate_common(
        (
            ("current_mix", x),
            ("messages", messages),
            ("z", z),
            ("forget_weights", forget_weights),
            ("gain_weights", gain_weights),
        )
    )
    if x.ndim != 2 or x.shape[1] != _HIDDEN_SIZE or x.shape[0] <= 0:
        raise ValueError("current_mix must have shape [T, 2304] with T > 0")
    if messages.ndim != 3 or messages.shape[2] != _HIDDEN_SIZE:
        raise ValueError("messages must have shape [T, S, 2304]")
    if messages.shape[0] != x.shape[0]:
        raise ValueError("messages token count must match current_mix")
    num_streams = messages.shape[1]
    if not 1 <= num_streams <= _MAX_STREAMS:
        raise ValueError(
            f"num streams must be in [1, {_MAX_STREAMS}], "
            f"received {num_streams}"
        )
    if tuple(z.shape) != (x.shape[0], num_streams, _GATE_RANK):
        raise ValueError(
            f"z must have shape [T, S, {_GATE_RANK}], "
            f"received {tuple(z.shape)}"
        )
    for name, weights in (
        ("forget_weights", forget_weights),
        ("gain_weights", gain_weights),
    ):
        if tuple(weights.shape) != (
            num_streams,
            _HIDDEN_SIZE,
            _GATE_RANK,
        ):
            raise ValueError(
                f"{name} must have shape [S, {_HIDDEN_SIZE}, "
                f"{_GATE_RANK}] (no bias), received {tuple(weights.shape)}"
            )
        _check_same_dtype_device(name, weights, x)
    _check_same_dtype_device("messages", messages, x)
    _check_device("z", z, x)


__all__ = [
    "grouped_message_gate_up_mix",
    "message_gate_up_mix",
]
