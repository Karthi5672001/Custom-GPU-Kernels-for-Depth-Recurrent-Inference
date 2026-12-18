"""Router scalar-chain fusions (exact: same ops, fewer kernels).

Pre-topk: ``biased = sigmoid(mm) + bias`` and the raw ``sigmoid(mm)``
kept for the later gather (one kernel instead of sigmoid + add).
Post-topk: ``weights = gather(scores, chosen) / (sum + eps) * scale``
in one kernel (instead of gather + sum + div + mul).  ``torch.topk``
stays in torch: its CUDA tie-breaking is implementation-defined and
a custom selection cannot be guaranteed to match it.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language import math as _tmath
from triton.language.extra import libdevice

_BLOCK = 128


@triton.jit
def _router_scores_kernel(
    mm_ptr,
    bias_ptr,
    biased_ptr,
    raw_ptr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(mm_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = _tmath.div_rn(1.0, 1.0 + libdevice.exp(-v))
    b = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(raw_ptr + offs, s, mask=mask)
    tl.store(biased_ptr + offs, s + b, mask=mask)


@triton.jit
def _router_weights_kernel(
    scores_ptr,
    chosen_ptr,
    out_ptr,
    eps,
    route_scale,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Fixed ascending accumulation, mirroring torch's small-tensor sum.
    offs = tl.arange(0, BLOCK)
    mask = offs < K
    idx = tl.load(chosen_ptr + offs, mask=mask, other=0)
    vals = tl.load(scores_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    total = tl.sum(tl.where(mask, vals, 0.0), axis=0)
    tl.store(
        out_ptr + offs,
        _tmath.div_rn(vals, total + eps) * route_scale,
        mask=mask,
    )


def router_scores(mm_out: torch.Tensor, bias: torch.Tensor):
    """Returns ``(biased_for_topk, raw_scores)``, each [N]."""
    n = mm_out.numel()
    biased = torch.empty_like(mm_out, dtype=torch.float32)
    raw = torch.empty_like(biased)
    _router_scores_kernel[(1,)](
        mm_out.reshape(-1),
        bias.reshape(-1),
        biased,
        raw,
        N=n,
        BLOCK=triton.next_power_of_2(n),
        num_warps=4,
    )
    return biased, raw


def router_weights(
    raw_scores: torch.Tensor,
    chosen: torch.Tensor,
    eps: float,
    route_scale: float,
) -> torch.Tensor:
    k = chosen.numel()
    out = torch.empty(chosen.shape, device=chosen.device, dtype=torch.float32)
    _router_weights_kernel[(1,)](
        raw_scores,
        chosen,
        out,
        float(eps),
        float(route_scale),
        K=k,
        BLOCK=triton.next_power_of_2(k),
        num_warps=1,
    )
    return out


__all__ = ["router_scores", "router_weights"]
