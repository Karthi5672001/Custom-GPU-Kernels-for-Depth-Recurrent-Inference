"""Attention gate + output projection in one kernel.

The decode path computes ``gated = bf16(ctx * sigmoid(gate))`` (one
kernel) and then ``gated @ W.T`` (a cuBLAS GEMV).  This fuses both: the
gate is applied while ``ctx`` is loaded into the projection's K loop, so
the gated vector never round-trips through HBM and the launch count
drops by one.

Operand rounding matches the bf16 matmul (both operands rounded to
bf16, FP32 accumulation); the reduction order differs from cuBLAS.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language import math as _tmath
from triton.language.extra import libdevice

_BLOCK_OUT = 32
_BLOCK_K = 256
_NUM_WARPS = 8


@triton.jit
def _gate_out_proj_kernel(
    ctx_ptr,
    gate_ptr,
    w_ptr,
    out_ptr,
    stride_w_row,
    OUT_DIM: tl.constexpr,
    IN_DIM: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_o = tl.program_id(axis=0)
    out_offsets = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_offsets < OUT_DIM

    acc = tl.zeros([BLOCK_OUT], dtype=tl.float32)
    for k_start in range(0, IN_DIM, BLOCK_K):
        k_offsets = k_start + tl.arange(0, BLOCK_K)
        ctx = tl.load(ctx_ptr + k_offsets).to(tl.float32)
        g = tl.load(gate_ptr + k_offsets).to(tl.float32)
        sig = _tmath.div_rn(1.0, 1.0 + libdevice.exp(-g))
        xs = (ctx * sig).to(tl.bfloat16)
        w = tl.load(
            w_ptr + out_offsets[:, None] * stride_w_row + k_offsets[None, :],
            mask=out_mask[:, None],
            other=0.0,
        )
        acc += tl.sum(w.to(tl.float32) * xs.to(tl.float32)[None, :], axis=1)

    tl.store(out_ptr + out_offsets, acc.to(tl.bfloat16).to(tl.float32), mask=out_mask)


def gate_out_projection(
    context: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """``bf16(ctx * sigmoid(gate)) @ weight.T`` in one launch.

    ``context``/``gate``: ``[in]`` FP32/BF16 (contiguous);
    ``weight``: ``[out, in]`` (the GGUF layout).  Returns BF16 ``[out]``\r\n    (the dtype the bf16 matmul it replaces produces).
    """
    in_dim = context.numel()
    out_dim = weight.shape[0]
    if tuple(weight.shape) != (out_dim, in_dim):
        raise ValueError("weight must have shape [out, in]")
    out = torch.empty(out_dim, device=context.device, dtype=torch.float32)
    _gate_out_proj_kernel[(triton.cdiv(out_dim, _BLOCK_OUT),)](
        context.reshape(-1),
        gate.reshape(-1),
        weight,
        out,
        weight.stride(0),
        OUT_DIM=out_dim,
        IN_DIM=in_dim,
        BLOCK_OUT=_BLOCK_OUT,
        BLOCK_K=_BLOCK_K,
        num_warps=_NUM_WARPS,
    )
    return out


__all__ = ["gate_out_projection"]
