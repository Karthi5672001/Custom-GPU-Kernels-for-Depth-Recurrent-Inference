"""Tests for the fused attention gate + output projection."""

from __future__ import annotations

import pytest
import torch

from kernels.attn_gate import gate_scale_round
from kernels.attn_out_proj import gate_out_projection

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA-capable GPU is required"
)


@requires_cuda
def test_gate_out_projection_matches_chain():
    g = torch.Generator().manual_seed(0)
    ctx = torch.randn(3072, generator=g).cuda()
    gate = torch.randn(3072, generator=g).cuda()
    w = (torch.randn(2304, 3072, generator=g) * 0.02).bfloat16().cuda()

    ref = (gate_scale_round(ctx, gate, 128) @ w.T).float()
    got = gate_out_projection(ctx, gate, w)
    # Same BF16 operands and BF16 output rounding; only the FP32
    # accumulation order differs.
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-3)


@requires_cuda
def test_gate_out_projection_rejects_bad_weight():
    g = torch.Generator().manual_seed(1)
    ctx = torch.randn(3072, generator=g).cuda()
    gate = torch.randn(3072, generator=g).cuda()
    with pytest.raises(ValueError):
        gate_out_projection(
            ctx, gate, torch.zeros(2304, 1024, dtype=torch.bfloat16, device="cuda")
        )
