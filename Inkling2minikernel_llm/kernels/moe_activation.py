"""Fused MoE gate/up softcap activation.

Computes, for each row of a ``[..., 2 * intermediate]`` gate_up
tensor, ``tanh(gate/cap_g) * cap_g * sigmoid(gate) *
tanh(up/cap_u) * cap_u`` in one kernel pass, replacing the chain
of elementwise torch ops in the batched adapter.  With
``round_bf16`` the result is rounded through BF16 (matching
``InklingModelReference._round`` in bf16 mode) in-kernel.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _tanh(values):
    # Same algebraic FP32 form as kernels/message_gate_up_mix.py:
    # clamping to [-20, 20] is exact in FP32 and keeps exp() safe.
    clamped = tl.minimum(tl.maximum(values, -20.0), 20.0)
    exp_neg2x = tl.exp(-2.0 * clamped)
    return (1.0 - exp_neg2x) / (1.0 + exp_neg2x)


@triton.jit
def _sigmoid(values):
    clamped = tl.minimum(tl.maximum(values, -20.0), 20.0)
    return 1.0 / (1.0 + tl.exp(-clamped))


@triton.jit
def _moe_activation_kernel(
    base_ptr,
    out_ptr,
    stride_row,
    gate_softcap: tl.constexpr,
    up_softcap: tl.constexpr,
    round_bf16: tl.constexpr,
    INTER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_r = tl.program_id(axis=0)
    pid_c = tl.program_id(axis=1)
    cols = pid_c * BLOCK + tl.arange(0, BLOCK)
    mask = cols < INTER
    base = base_ptr + pid_r * stride_row
    g = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + INTER + cols, mask=mask, other=0.0).to(tl.float32)
    a = (
        _tanh(g / gate_softcap)
        * gate_softcap
        * _sigmoid(g)
        * _tanh(u / up_softcap)
        * up_softcap
    )
    if round_bf16:
        a = a.to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + pid_r * INTER + cols, a, mask=mask)


def moe_activation(
    gate_up: torch.Tensor,
    gate_softcap: float,
    up_softcap: float,
    round_bf16: bool = False,
) -> torch.Tensor:
    """Fused activation over rows of ``gate_up[..., 2 * intermediate]``.

    ``gate_up`` is viewed as ``[rows, 2 * intermediate]``; returns
    FP32 ``[rows, intermediate]``.  Non-contiguous inputs fall back
    to a contiguous copy via ``reshape`` (adapter inputs are the
    contiguous grouped-GEMM output, so this is a view there).
    """
    if gate_up.dim() < 1 or gate_up.shape[-1] % 2 != 0:
        raise ValueError("gate_up last dim must be even")
    two_i = gate_up.shape[-1]
    inter = two_i // 2
    rows = gate_up.numel() // two_i
    x = gate_up.reshape(rows, two_i)
    out = torch.empty((rows, inter), device=x.device, dtype=torch.float32)
    if rows == 0:
        return out
    block = 1024
    grid = (rows, triton.cdiv(inter, block))
    _moe_activation_kernel[grid](
        x,
        out,
        x.stride(0),
        float(gate_softcap),
        float(up_softcap),
        bool(round_bf16),
        INTER=inter,
        BLOCK=block,
        num_warps=4,
    )
    return out


__all__ = ["moe_activation"]
