"""Tau-scale + round fusion after the existing clip (exact).

``out = bf16_round(x * tau)`` in one kernel (x is already bf16-valued
at its own rounding point).  In-place ``out is x`` is safe: each
element is read once and written once, no cross-element dependency.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _tau_round_kernel(
    x_ptr,
    out_ptr,
    tau,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = (v * tau).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + offs, r, mask=mask)


def tau_round(
    x: torch.Tensor, tau: float, out: torch.Tensor | None = None
) -> torch.Tensor:
    x1 = x.reshape(-1)
    n = x1.numel()
    if out is None:
        out = torch.empty(x1.shape, device=x.device, dtype=torch.float32)
    _tau_round_kernel[(1,)](
        x1,
        out,
        float(tau),
        N=n,
        BLOCK=triton.next_power_of_2(n),
        num_warps=4,
    )
    return out


__all__ = ["tau_round"]
