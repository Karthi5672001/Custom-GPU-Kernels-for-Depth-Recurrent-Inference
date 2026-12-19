"""Fused attention-side scalings: L2 clip and RMS norm in one kernel.

The decode path applies these per visit to small tensors
(``[heads, 128]`` for q/k/v, ``[heads, 16]`` for the relative bias).
In torch each is a chain of ~5 kernels (norm reduction, epsilon add,
divide, clamp, multiply -- plus a bf16 round); here it is one launch.

Math matches ``model_reference._l2_clip`` / ``_unweighted_norm``:
``x * clamp(threshold / (||x|| + eps), max=1)`` and
``x * rsqrt(mean(x^2) + eps)``.  The reduction order differs from
torch's so the scalar is not bit-identical; values are rounded to
bf16 at the end where the reference rounds, which absorbs the ulp.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _l2_clip_kernel(
    x_ptr,
    out_ptr,
    threshold,
    clip_eps,
    ROWS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    OUT_BF16: tl.constexpr,
):
    row = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < DIM
    x = tl.load(x_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    norm = tl.sqrt(tl.sum(x * x, axis=0))
    scale = tl.minimum(threshold / (norm + clip_eps), 1.0)
    out = x * scale
    if OUT_BF16:
        tl.store(out_ptr + row * DIM + cols, out.to(tl.bfloat16), mask=mask)
    else:
        tl.store(out_ptr + row * DIM + cols, out, mask=mask)


@triton.jit
def _rms_norm_kernel(
    x_ptr,
    out_ptr,
    epsilon,
    ROWS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    OUT_BF16: tl.constexpr,
):
    row = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < DIM
    x = tl.load(x_ptr + row * DIM + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / DIM
    out = x * tl.rsqrt(mean_sq + epsilon)
    if OUT_BF16:
        tl.store(out_ptr + row * DIM + cols, out.to(tl.bfloat16), mask=mask)
    else:
        tl.store(out_ptr + row * DIM + cols, out, mask=mask)


def l2_clip(
    x: torch.Tensor,
    threshold: float,
    clip_epsilon: float,
    *,
    out_bf16: bool = False,
) -> torch.Tensor:
    """``x * clamp(threshold / (||x|| + eps), max=1)`` over the last dim."""
    rows = x.numel() // x.shape[-1]
    dim = x.shape[-1]
    out = torch.empty_like(x, dtype=torch.bfloat16 if out_bf16 else torch.float32)
    _l2_clip_kernel[(rows,)](
        x.reshape(rows, dim),
        out,
        float(threshold),
        float(clip_epsilon),
        ROWS=rows,
        DIM=dim,
        BLOCK_D=triton.next_power_of_2(dim),
        OUT_BF16=bool(out_bf16),
        num_warps=min(8, max(1, triton.next_power_of_2(dim) // 32)),
    )
    return out


def rms_norm(
    x: torch.Tensor,
    epsilon: float,
    *,
    out_bf16: bool = False,
) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps)`` over the last dim."""
    rows = x.numel() // x.shape[-1]
    dim = x.shape[-1]
    out = torch.empty_like(x, dtype=torch.bfloat16 if out_bf16 else torch.float32)
    _rms_norm_kernel[(rows,)](
        x.reshape(rows, dim),
        out,
        float(epsilon),
        ROWS=rows,
        DIM=dim,
        BLOCK_D=triton.next_power_of_2(dim),
        OUT_BF16=bool(out_bf16),
        num_warps=min(8, max(1, triton.next_power_of_2(dim) // 32)),
    )
    return out


__all__ = ["l2_clip", "rms_norm"]
