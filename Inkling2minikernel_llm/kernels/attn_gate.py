"""Attention-gate epilogue fusion (exact).

``gated = bf16_round(context[heads, dim] * sigmoid(gate[heads]))``
in one kernel instead of sigmoid + multiply + 2 cast kernels.
``sigmoid`` is bit-exact vs ``torch.sigmoid`` on fp32 CUDA
(libdevice exp + round-to-nearest division, verified); the bf16
round matches ``port._round``.  The output is stored as BF16 --
the following projection casts to BF16 anyway (``_proj_r``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language import math as _tmath
from triton.language.extra import libdevice


@triton.jit
def _gate_scale_round_kernel(
    ctx_ptr,
    gate_ptr,
    out_ptr,
    N: tl.constexpr,
    DIM: tl.constexpr,
    PER_HEAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    ctx = tl.load(ctx_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    gate_idx = offs // DIM if PER_HEAD else offs
    g = tl.load(gate_ptr + gate_idx, mask=mask, other=0.0).to(tl.float32)
    sig = _tmath.div_rn(1.0, 1.0 + libdevice.exp(-g))
    val = (ctx * sig).to(tl.bfloat16)
    tl.store(out_ptr + offs, val, mask=mask)


def gate_scale_round(
    context: torch.Tensor, gate: torch.Tensor, dim: int
) -> torch.Tensor:
    """``bf16(ctx * sigmoid(gate))`` with gate broadcast like torch.

    ``context``: [heads * dim] FP32 (contiguous); ``gate``: either
    [heads * dim] (per-element, the model's form) or [heads]
    (per-head broadcast).  Returns BF16 [heads * dim].
    """
    n = context.numel()
    gate = gate.reshape(-1)
    per_head = gate.numel() != n
    out = torch.empty(n, device=context.device, dtype=torch.bfloat16)
    _gate_scale_round_kernel[(1,)](
        context.reshape(-1),
        gate,
        out,
        N=n,
        DIM=int(dim),
        PER_HEAD=per_head,
        BLOCK=triton.next_power_of_2(n),
        num_warps=4,
    )
    return out


__all__ = ["gate_scale_round"]
