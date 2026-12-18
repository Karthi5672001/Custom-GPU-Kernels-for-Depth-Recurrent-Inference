"""Rounding fences: rounding points the compiler cannot see through.

A fused kernel can silently change a model's numerics: Triton/LLVM keeps an
fp32 product live across ``.to(bf16).to(fp32)`` and contracts ``a*b+c`` into an
FMA, so a fusion may compute ``round(r + w*n)`` where the reference computes
``round(r + round(w*n))``.  A *rounding fence* is an inline PTX instruction
(``cvt.rn.bf16.f32``, ``mul.rn.f32``) that performs exactly one IEEE rounding
which the compiler can neither drop nor merge with a neighbour.

These helpers are the toolkit for exact fusions (see
``docs/FENCE_FUSION_PLAN.md``).  The ``fence_*`` functions are meant to be
called inside a ``@triton.jit`` kernel; the ``fenced_*`` functions are the
host-level wrappers that allocate output tensors.

* :func:`fence_bf16` / :func:`fenced_bf16_round` -- round fp32 to bf16 and
  back to fp32 (one RN rounding, ties-to-even).
* :func:`fence_mul` / :func:`fenced_mul` -- an fp32 multiply that cannot be
  contracted into a following add (no FMA fusion).
* :func:`fence_residual_delta` / :func:`fenced_residual_delta` --
  ``round(residual + round(x)) - residual``: the MoE tail's rounding point
  moved into the producer so the consumer can just add the delta.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK = 1024


@triton.jit
def fence_bf16(v):
    """One IEEE round-to-nearest-even to bf16 and back, in fp32.

    The ``.b16`` temp keeps the packed bf16 destination out of the fp32
    operand's register.
    """
    return tl.inline_asm_elementwise(
        asm="{ .reg .b16 t; cvt.rn.bf16.f32 t, $1; cvt.f32.bf16 $0, t; }",
        constraints="=f,f",
        args=[v],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def fence_mul(a, b):
    """``a * b`` in fp32 that cannot be fused into a following add (no FMA)."""
    return tl.inline_asm_elementwise(
        asm="mul.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def fence_residual_delta(v, residual):
    """``round(residual + round(v)) - residual`` with both roundings fenced.

    Matches the reference chain ``(r + v.to(bf16).float()).to(bf16).float()
    - r`` exactly; the consumer computes ``residual + delta`` to recover the
    rounded sum without a further rounding point.
    """
    p = fence_bf16(v)
    return fence_bf16(p + residual) - residual


@triton.jit
def _fence_bf16_round_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, fence_bf16(v), mask=mask)


@triton.jit
def _fence_mul_kernel(a_ptr, b_ptr, out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, fence_mul(a, b), mask=mask)


@triton.jit
def _fence_residual_delta_kernel(
    v_ptr, res_ptr, delta_ptr, N, BLOCK: tl.constexpr
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)
    r = tl.load(res_ptr + offs, mask=mask, other=0.0)
    tl.store(delta_ptr + offs, fence_residual_delta(v, r), mask=mask)


def fenced_bf16_round(x: torch.Tensor) -> torch.Tensor:
    """``x.to(bfloat16).float()`` with a rounding fence the compiler honours."""
    x = x.contiguous()
    out = torch.empty_like(x, dtype=torch.float32)
    n = x.numel()
    if n:
        _fence_bf16_round_kernel[(triton.cdiv(n, _BLOCK),)](
            x, out, n, BLOCK=_BLOCK, num_warps=4
        )
    return out


def fenced_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a * b`` in fp32 that cannot be fused into a following add (no FMA)."""
    a = a.contiguous()
    b = b.contiguous()
    out = torch.empty_like(a, dtype=torch.float32)
    n = a.numel()
    if n:
        _fence_mul_kernel[(triton.cdiv(n, _BLOCK),)](
            a, b, out, n, BLOCK=_BLOCK, num_warps=4
        )
    return out


def fenced_residual_delta(
    x: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    """``round(residual + round(x)) - residual``, both roundings fenced."""
    if x.shape != residual.shape:
        raise ValueError("x and residual must have the same shape")
    x = x.contiguous()
    residual = residual.contiguous()
    out = torch.empty_like(x, dtype=torch.float32)
    n = x.numel()
    if n:
        _fence_residual_delta_kernel[(triton.cdiv(n, _BLOCK),)](
            x, residual, out, n, BLOCK=_BLOCK, num_warps=4
        )
    return out


__all__ = [
    "fence_bf16",
    "fence_mul",
    "fence_residual_delta",
    "fenced_bf16_round",
    "fenced_mul",
    "fenced_residual_delta",
]
