"""Tests for the fused MoE gate/up softcap activation kernel."""

from __future__ import annotations

import pytest
import torch

from kernels.moe_activation import moe_activation

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)

GC, UC = 12.0, 9.0


def _reference(gate_up, round_bf16=False):
    inter = gate_up.shape[-1] // 2
    gate, up = gate_up[..., :inter], gate_up[..., inter:]
    act = (
        torch.tanh(gate / GC) * GC
        * torch.sigmoid(gate)
        * torch.tanh(up / UC) * UC
    )
    if round_bf16:
        act = act.to(torch.bfloat16).float()
    return act.reshape(-1, inter)


@requires_cuda
@pytest.mark.parametrize("round_bf16", [False, True])
@pytest.mark.parametrize("shape", [(64, 64), (4, 8, 128), (1, 2)])
def test_moe_activation_matches_formula(shape, round_bf16):
    generator = torch.Generator(device="cpu").manual_seed(0)
    gate_up = (torch.randn(shape, generator=generator) * 3).cuda()
    out = moe_activation(gate_up, GC, UC, round_bf16=round_bf16)
    expected = _reference(gate_up.float(), round_bf16=round_bf16)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)


@requires_cuda
def test_moe_activation_is_graph_capturable():
    generator = torch.Generator(device="cuda").manual_seed(0)
    x_static = torch.randn((32, 128), device="cuda", generator=generator)
    static_out = torch.empty((32, 64), device="cuda", dtype=torch.float32)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out.copy_(moe_activation(x_static, GC, UC, round_bf16=True))
    torch.cuda.synchronize()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        static_out, moe_activation(x_static, GC, UC, round_bf16=True),
        rtol=0.0, atol=0.0,
    )
