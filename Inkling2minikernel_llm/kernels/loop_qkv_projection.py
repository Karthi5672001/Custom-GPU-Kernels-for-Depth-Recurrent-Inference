"""Loop-aware QKV projection (Milestone 12, version 1).

Unlike the pass-1 common-input packed projection, passes 2 and 3 have
*distinct* gated inputs per stream.  Version 1 therefore runs three
independently validated RMS-scaled projections — one per stream, each
with its own mixed input, inverse-RMS and learned norm weight — and packs
the results into ``[T, 5120]`` as ``[Q | K | V]``, ready for the existing
validated ``packed_qkv_postprocess`` kernel.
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
_Q_WIDTH = CONTRACT.q_width
_K_WIDTH = CONTRACT.k_width
_V_WIDTH = CONTRACT.v_width
_PACKED_WIDTH = CONTRACT.packed_qkv_width


@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 32},
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32},
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 32},
            num_warps=8,
            num_stages=3,
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32},
            num_warps=8,
            num_stages=4,
        ),
    ],
    key=["NUM_TOKENS", "OUTPUT_WIDTH"],
)
@triton.jit
def _stream_projection_kernel(
    x_ptr,
    inverse_rms_ptr,
    norm_weight_ptr,
    weight_ptr,
    output_ptr,
    stride_x_row,
    stride_inverse_rms,
    stride_weight_row,
    stride_output_row,
    NUM_TOKENS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    program_m = tl.program_id(axis=0)
    program_n = tl.program_id(axis=1)

    token_offsets = program_m * BLOCK_M + tl.arange(0, BLOCK_M)
    output_offsets = program_n * BLOCK_N + tl.arange(0, BLOCK_N)
    token_mask = token_offsets < NUM_TOKENS
    output_mask = output_offsets < OUTPUT_WIDTH

    inverse_rms = tl.load(
        inverse_rms_ptr + token_offsets * stride_inverse_rms,
        mask=token_mask,
        other=0.0,
    ).to(tl.float32)

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in range(0, HIDDEN_SIZE, BLOCK_K):
        k_offsets = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offsets < HIDDEN_SIZE

        x_tile = tl.load(
            x_ptr
            + token_offsets[:, None] * stride_x_row
            + k_offsets[None, :],
            mask=token_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        norm_weight = tl.load(
            norm_weight_ptr + k_offsets,
            mask=k_mask,
            other=0.0,
        ).to(tl.float32)

        # RMS scaling in the GEMM prologue; the normalised input is never
        # materialised.
        normalised = (
            x_tile.to(tl.float32)
            * norm_weight[None, :]
            * inverse_rms[:, None]
        )

        weight_tile = tl.load(
            weight_ptr
            + k_offsets[:, None] * stride_weight_row
            + output_offsets[None, :],
            mask=k_mask[:, None] & output_mask[None, :],
            other=0.0,
        )

        accumulator = tl.dot(
            normalised.to(weight_tile.dtype),
            weight_tile,
            accumulator,
        )

    tl.store(
        output_ptr
        + token_offsets[:, None] * stride_output_row
        + output_offsets[None, :],
        accumulator,
        mask=token_mask[:, None] & output_mask[None, :],
    )


def _project_stream(
    x: torch.Tensor,
    inverse_rms: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
) -> None:
    num_tokens = x.shape[0]
    output_width = weight.shape[1]

    grid = lambda meta: (
        triton.cdiv(num_tokens, meta["BLOCK_M"]),
        triton.cdiv(output_width, meta["BLOCK_N"]),
    )
    _stream_projection_kernel[grid](
        x,
        inverse_rms,
        norm_weight,
        weight,
        output,
        x.stride(0),
        inverse_rms.stride(0),
        weight.stride(0),
        output.stride(0),
        NUM_TOKENS=num_tokens,
        HIDDEN_SIZE=_HIDDEN_SIZE,
        OUTPUT_WIDTH=output_width,
    )


def loop_qkv_projection(
    mixed_q: torch.Tensor,
    mixed_k: torch.Tensor,
    mixed_v: torch.Tensor,
    inverse_rms_q: torch.Tensor,
    inverse_rms_k: torch.Tensor,
    inverse_rms_v: torch.Tensor,
    norm_weight_q: torch.Tensor,
    norm_weight_k: torch.Tensor,
    norm_weight_v: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    weight_v: torch.Tensor,
) -> torch.Tensor:
    """Project the three gated streams and pack ``[Q | K | V]``.

    Per stream: ``out = (x * norm_weight * inv_rms[:, None]) @ W`` with
    ``W_Q: [2304, 3072]``, ``W_K/W_V: [2304, 1024]`` in mathematical GEMM
    layout.  Returns ``packed_qkv: [T, 5120]`` in the input dtype,
    ready for the validated packed QKV post-processing kernel.
    """
    _validate_inputs(
        mixed_q,
        mixed_k,
        mixed_v,
        inverse_rms_q,
        inverse_rms_k,
        inverse_rms_v,
        norm_weight_q,
        norm_weight_k,
        norm_weight_v,
        weight_q,
        weight_k,
        weight_v,
    )

    num_tokens = mixed_q.shape[0]
    packed = torch.empty(
        (num_tokens, _PACKED_WIDTH),
        device=mixed_q.device,
        dtype=mixed_q.dtype,
    )

    _project_stream(
        mixed_q,
        inverse_rms_q,
        norm_weight_q,
        weight_q,
        packed[:, :_Q_WIDTH],
    )
    _project_stream(
        mixed_k,
        inverse_rms_k,
        norm_weight_k,
        weight_k,
        packed[:, _Q_WIDTH : _Q_WIDTH + _K_WIDTH],
    )
    _project_stream(
        mixed_v,
        inverse_rms_v,
        norm_weight_v,
        weight_v,
        packed[:, _Q_WIDTH + _K_WIDTH :],
    )
    return packed


def loop_qkv_projection_reference(
    mixed_q: torch.Tensor,
    mixed_k: torch.Tensor,
    mixed_v: torch.Tensor,
    inverse_rms_q: torch.Tensor,
    inverse_rms_k: torch.Tensor,
    inverse_rms_v: torch.Tensor,
    norm_weight_q: torch.Tensor,
    norm_weight_k: torch.Tensor,
    norm_weight_v: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    weight_v: torch.Tensor,
) -> torch.Tensor:
    """Independent FP32 PyTorch reference for the loop-aware projection."""
    parts = []
    for x, inv, norm_weight, weight in (
        (mixed_q, inverse_rms_q, norm_weight_q, weight_q),
        (mixed_k, inverse_rms_k, norm_weight_k, weight_k),
        (mixed_v, inverse_rms_v, norm_weight_v, weight_v),
    ):
        normalised = (
            x.float()
            * norm_weight.float()[None, :]
            * inv.float()[:, None]
        )
        parts.append(
            (normalised @ weight.float()).to(x.dtype)
        )
    return torch.cat(parts, dim=1)


def _validate_stream_inputs(name, x, inv, norm_weight, weight, width, reference):
    if tuple(x.shape) != tuple(reference.shape):
        raise ValueError(f"{name} input must match mixed_q shape")
    if tuple(inv.shape) != (reference.shape[0],):
        raise ValueError(f"inverse_rms for {name} must have shape [T]")
    if tuple(norm_weight.shape) != (_HIDDEN_SIZE,):
        raise ValueError(
            f"norm_weight for {name} must have shape [{_HIDDEN_SIZE}]"
        )
    if tuple(weight.shape) != (_HIDDEN_SIZE, width):
        raise ValueError(
            f"weight for {name} must have shape "
            f"[{_HIDDEN_SIZE}, {width}], received {tuple(weight.shape)}"
        )
    for tensor_name, tensor in (
        (f"{name} input", x),
        (f"{name} norm_weight", norm_weight),
        (f"{name} weight", weight),
    ):
        if tensor.dtype != reference.dtype:
            raise TypeError(
                f"{tensor_name} must use the same dtype as mixed_q"
            )
        if tensor.device != reference.device:
            raise ValueError(
                f"{tensor_name} and mixed_q must be on the same device"
            )
        if tensor.stride(-1) != 1:
            raise ValueError(
                f"{tensor_name} must be contiguous along its last dimension"
            )
    if inv.dtype != torch.float32:
        raise TypeError(
            f"inverse_rms for {name} must be FP32, received {inv.dtype}"
        )
    if inv.device != reference.device:
        raise ValueError(
            f"inverse_rms for {name} must be on the same device as mixed_q"
        )


def _validate_inputs(
    mixed_q,
    mixed_k,
    mixed_v,
    inverse_rms_q,
    inverse_rms_k,
    inverse_rms_v,
    norm_weight_q,
    norm_weight_k,
    norm_weight_v,
    weight_q,
    weight_k,
    weight_v,
):
    tensors = (
        ("mixed_q", mixed_q),
        ("mixed_k", mixed_k),
        ("mixed_v", mixed_v),
        ("inverse_rms_q", inverse_rms_q),
        ("inverse_rms_k", inverse_rms_k),
        ("inverse_rms_v", inverse_rms_v),
        ("norm_weight_q", norm_weight_q),
        ("norm_weight_k", norm_weight_k),
        ("norm_weight_v", norm_weight_v),
        ("weight_q", weight_q),
        ("weight_k", weight_k),
        ("weight_v", weight_v),
    )
    for name, tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor")

    if mixed_q.ndim != 2 or mixed_q.shape[1] != _HIDDEN_SIZE:
        raise ValueError("mixed_q must have shape [T, 2304]")
    if mixed_q.shape[0] <= 0:
        raise ValueError("mixed_q must contain at least one token")
    if mixed_q.dtype not in _ALLOWED_DTYPES:
        raise TypeError(
            "mixed_q must use FP16, BF16 or FP32, "
            f"received {mixed_q.dtype}"
        )
    if mixed_q.stride(-1) != 1:
        raise ValueError(
            "mixed_q must be contiguous along the hidden dimension"
        )

    _validate_stream_inputs(
        "Q", mixed_q, inverse_rms_q, norm_weight_q, weight_q,
        _Q_WIDTH, mixed_q,
    )
    _validate_stream_inputs(
        "K", mixed_k, inverse_rms_k, norm_weight_k, weight_k,
        _K_WIDTH, mixed_q,
    )
    _validate_stream_inputs(
        "V", mixed_v, inverse_rms_v, norm_weight_v, weight_v,
        _V_WIDTH, mixed_q,
    )


__all__ = [
    "loop_qkv_projection",
    "loop_qkv_projection_reference",
]
