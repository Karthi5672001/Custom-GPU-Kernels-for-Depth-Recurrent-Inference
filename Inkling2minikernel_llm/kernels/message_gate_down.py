"""Triton kernel for the message-gate down projection.

Computes ``z = P [RMSNorm0(x); RMSNorm0(m)]`` without materialising the
``[T, 4608]`` concatenation: inverse-RMS scales are applied while each
half is loaded into the projection.  One program handles one
``(token, stream)`` row; the kernel is generic over the stream count so
the same code serves the single gate (``NUM_STREAMS=1``) and the grouped
three-gate path (Milestone 10).

Two streaming passes over the hidden dimension: one for the two
sum-of-squares statistics, one applying ``P`` in 128-wide column blocks
for each half.
"""

from __future__ import annotations

import math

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
_GATE_DOWN_WIDTH = CONTRACT.gate_down_width
_MAX_STREAMS = 8
_BLOCK_CHUNK = 1024
_BLOCK_K = 256  # Nsight: latency-bound kernel (2% SM duty); wider tiles shorten the dependent-load chain (34.7 vs 39.2 us)
_NUM_WARPS = 16  # Nsight: latency-bound; more warps = more loads in flight (28.5 vs 34.0 us at 8)
_NUM_STAGES = 3


@triton.jit
def _message_gate_down_kernel(
    x_ptr,
    m_ptr,
    p_ptr,
    z_ptr,
    inv_x_ptr,
    inv_m_ptr,
    stride_x_token,
    stride_m_token,
    stride_m_stream,
    stride_p_stream,
    stride_p_row,
    stride_z_row,
    HIDDEN_SIZE: tl.constexpr,
    GATE_RANK: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    BLOCK_CHUNK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_RANK: tl.constexpr,
    EPSILON: tl.constexpr,
    RETURN_DEBUG: tl.constexpr,
):
    row = tl.program_id(axis=0)
    token = row // NUM_STREAMS
    stream = row % NUM_STREAMS

    # Statistics sweep: sum of squares for both halves.
    sum_squares_x = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)
    sum_squares_m = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)
    for chunk_start in range(0, HIDDEN_SIZE, BLOCK_CHUNK):
        chunk_offsets = chunk_start + tl.arange(0, BLOCK_CHUNK)
        chunk_mask = chunk_offsets < HIDDEN_SIZE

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

        sum_squares_x += x_values * x_values
        sum_squares_m += m_values * m_values

    inv_x = tl.rsqrt(
        tl.sum(sum_squares_x, axis=0) / HIDDEN_SIZE + EPSILON
    )
    inv_m = tl.rsqrt(
        tl.sum(sum_squares_m, axis=0) / HIDDEN_SIZE + EPSILON
    )

    if RETURN_DEBUG:
        tl.store(inv_x_ptr + row, inv_x)
        tl.store(inv_m_ptr + row, inv_m)

    # Projection sweep: z += P_half @ (half * inv) in column blocks.
    rank_offsets = tl.arange(0, BLOCK_RANK)
    rank_mask = rank_offsets < GATE_RANK
    z_acc = tl.zeros([BLOCK_RANK], dtype=tl.float32)

    for k_start in range(0, HIDDEN_SIZE, BLOCK_K):
        k_offsets = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offsets < HIDDEN_SIZE

        x_values = tl.load(
            x_ptr + token * stride_x_token + k_offsets,
            mask=k_mask,
            other=0.0,
        ).to(tl.float32)
        p_tile_x = tl.load(
            p_ptr
            + stream * stride_p_stream
            + rank_offsets[:, None] * stride_p_row
            + k_offsets[None, :],
            mask=rank_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        z_acc += tl.sum(
            p_tile_x * (x_values * inv_x)[None, :], axis=1
        )

        m_values = tl.load(
            m_ptr
            + token * stride_m_token
            + stream * stride_m_stream
            + k_offsets,
            mask=k_mask,
            other=0.0,
        ).to(tl.float32)
        p_tile_m = tl.load(
            p_ptr
            + stream * stride_p_stream
            + rank_offsets[:, None] * stride_p_row
            + (k_offsets + HIDDEN_SIZE)[None, :],
            mask=rank_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        z_acc += tl.sum(
            p_tile_m * (m_values * inv_m)[None, :], axis=1
        )

    tl.store(
        z_ptr + row * stride_z_row + rank_offsets,
        z_acc,
        mask=rank_mask,
    )


def _launch_down(
    x: torch.Tensor,
    messages: torch.Tensor,
    down_weight: torch.Tensor,
    num_streams: int,
    epsilon: float,
    return_debug: bool,
):
    """Shared launcher. ``messages``/``down_weight`` may be single-stream."""
    num_tokens = x.shape[0]
    rows = num_tokens * num_streams

    # Bottleneck activations stay FP32 between kernels (matching the
    # reference internals); rounding z to BF16 here would needlessly
    # perturb every downstream gate value.
    z = torch.empty(
        (rows, _GATE_RANK),
        device=x.device,
        dtype=torch.float32,
    )
    if return_debug:
        inv_x = torch.empty(rows, device=x.device, dtype=torch.float32)
        inv_m = torch.empty_like(inv_x)
    else:
        inv_x = z
        inv_m = z

    _message_gate_down_kernel[(rows,)](
        x,
        messages,
        down_weight,
        z,
        inv_x,
        inv_m,
        x.stride(0),
        messages.stride(0),
        messages.stride(1) if messages.ndim == 3 else 0,
        down_weight.stride(0) if down_weight.ndim == 3 else 0,
        down_weight.stride(-2),
        z.stride(0),
        HIDDEN_SIZE=_HIDDEN_SIZE,
        GATE_RANK=_GATE_RANK,
        NUM_STREAMS=num_streams,
        BLOCK_CHUNK=_BLOCK_CHUNK,
        BLOCK_K=_BLOCK_K,
        BLOCK_RANK=triton.next_power_of_2(_GATE_RANK),
        EPSILON=float(epsilon),
        RETURN_DEBUG=return_debug,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )
    return z, inv_x, inv_m


def message_gate_down(
    current_mix: torch.Tensor,
    message: torch.Tensor,
    down_weight: torch.Tensor,
    epsilon: float = 1e-6,
    *,
    return_debug: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Triton gate down projection for one gate.

    Inputs are ``x: [T, 2304]``, ``m: [T, 2304]``, ``P: [64, 4608]``
    (no bias).  Returns FP32 ``z: [T, 64]``, or
    ``(z, inv_rms_x, inv_rms_m)`` with FP32 ``[T]`` statistics in debug
    mode.  The ``[T, 4608]`` concatenation is never materialised.
    """
    _validate_single(current_mix, message, down_weight, epsilon)
    z, inv_x, inv_m = _launch_down(
        current_mix, message, down_weight, 1, epsilon, return_debug
    )
    if return_debug:
        return z, inv_x, inv_m
    return z


def grouped_message_gate_down(
    current_mix: torch.Tensor,
    messages: torch.Tensor,
    down_weights: torch.Tensor,
    epsilon: float = 1e-6,
    *,
    return_debug: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched down projection for S>1 streams.

    ``messages: [T, S, 2304]``, ``down_weights: [S, 64, 4608]`` →
    ``z: [T, S, 64]`` (debug adds FP32 ``inv_rms_x``/``inv_rms_m`` of
    shape ``[T, S]``).
    """
    _validate_grouped(current_mix, messages, down_weights, epsilon)
    num_streams = messages.shape[1]
    z, inv_x, inv_m = _launch_down(
        current_mix, messages, down_weights, num_streams, epsilon, return_debug
    )
    z = z.view(current_mix.shape[0], num_streams, _GATE_RANK)
    if return_debug:
        shape = (current_mix.shape[0], num_streams)
        return z, inv_x.view(shape), inv_m.view(shape)
    return z


def _validate_base_tensors(tensors, epsilon):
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

    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise TypeError("epsilon must be a real scalar")
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and greater than zero")


def _validate_single(x, m, down, epsilon):
    _validate_base_tensors(
        (("current_mix", x), ("message", m), ("down_weight", down)),
        epsilon,
    )
    if x.ndim != 2 or x.shape[1] != _HIDDEN_SIZE or x.shape[0] <= 0:
        raise ValueError("current_mix must have shape [T, 2304] with T > 0")
    if m.shape != x.shape:
        raise ValueError("message must match current_mix shape")
    if tuple(down.shape) != (_GATE_RANK, _GATE_DOWN_WIDTH):
        raise ValueError(
            f"down_weight must have shape [{_GATE_RANK}, "
            f"{_GATE_DOWN_WIDTH}] (no bias), received {tuple(down.shape)}"
        )
    for name, tensor in (("message", m), ("down_weight", down)):
        if tensor.dtype != x.dtype:
            raise TypeError(f"{name} must use the same dtype as current_mix")
        if tensor.device != x.device:
            raise ValueError(
                f"{name} and current_mix must be on the same device"
            )


def _validate_grouped(x, messages, down_weights, epsilon):
    _validate_base_tensors(
        (
            ("current_mix", x),
            ("messages", messages),
            ("down_weights", down_weights),
        ),
        epsilon,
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
    if tuple(down_weights.shape) != (
        num_streams,
        _GATE_RANK,
        _GATE_DOWN_WIDTH,
    ):
        raise ValueError(
            f"down_weights must have shape [S, {_GATE_RANK}, "
            f"{_GATE_DOWN_WIDTH}], received {tuple(down_weights.shape)}"
        )
    for name, tensor in (("messages", messages), ("down_weights", down_weights)):
        if tensor.dtype != x.dtype:
            raise TypeError(f"{name} must use the same dtype as current_mix")
        if tensor.device != x.device:
            raise ValueError(
                f"{name} and current_mix must be on the same device"
            )


__all__ = [
    "grouped_message_gate_down",
    "message_gate_down",
]
