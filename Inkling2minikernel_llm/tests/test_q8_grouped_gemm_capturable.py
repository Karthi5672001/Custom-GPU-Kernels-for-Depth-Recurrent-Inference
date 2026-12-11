"""Tests for the capturable (static-metadata) grouped Q8 GEMM."""

from __future__ import annotations

import pytest
import torch

from kernels.q8_grouped_gemm import (
    q8_grouped_expert_gemm,
    q8_grouped_expert_gemm_capturable,
)
from tests.test_q8_grouped_gemm import _reference, _synthetic

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)


@requires_cuda
@pytest.mark.parametrize("num_tokens", [1, 8, 128, 512])
@pytest.mark.parametrize("grid_z", [1, 4, 8])
def test_capturable_matches_grouped(num_tokens, grid_z):
    scales_cpu, quants_cpu = _synthetic(
        num_experts=128, out_dim=384, in_dim=256, seed=num_tokens
    )
    scales = scales_cpu.cuda()
    quants = quants_cpu.cuda()
    generator = torch.Generator(device="cpu").manual_seed(0)
    x = (
        torch.randn((num_tokens, 256), generator=generator)
        .cuda()
        .to(torch.bfloat16)
    )
    expert_ids = torch.randint(
        0, 128, (num_tokens, 8), generator=generator
    ).cuda()

    output = q8_grouped_expert_gemm_capturable(
        x, expert_ids, scales, quants, grid_z=grid_z
    )
    expected = q8_grouped_expert_gemm(x, expert_ids, scales, quants)
    reference = _reference(x, expert_ids, scales, quants)

    torch.testing.assert_close(output, expected, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(
        output, reference, rtol=1e-2, atol=1e-2
    )


@requires_cuda
def test_capturable_skewed_routing():
    # All tokens routed to a few experts: stride loop must cover many
    # token blocks per expert.
    scales_cpu, quants_cpu = _synthetic(
        num_experts=16, out_dim=128, in_dim=128, seed=5
    )
    scales = scales_cpu.cuda()
    quants = quants_cpu.cuda()
    x = torch.randn((256, 128), device="cuda", dtype=torch.bfloat16)
    expert_ids = torch.full((256, 8), 3, device="cuda", dtype=torch.int64)
    expert_ids[:, ::2] = 7

    output = q8_grouped_expert_gemm_capturable(
        x, expert_ids, scales, quants, grid_z=2
    )
    expected = q8_grouped_expert_gemm(x, expert_ids, scales, quants)
    torch.testing.assert_close(output, expected, rtol=1e-3, atol=1e-3)


@requires_cuda
def test_capturable_is_graph_capturable():
    scales_cpu, quants_cpu = _synthetic(seed=11)
    scales = scales_cpu.cuda()
    quants = quants_cpu.cuda()
    generator = torch.Generator(device="cuda").manual_seed(0)
    x_static = torch.randn((32, 256), device="cuda", generator=generator)
    ids_static = torch.randint(
        0, 16, (32, 8), device="cuda", generator=generator
    )

    def run():
        return q8_grouped_expert_gemm_capturable(
            x_static, ids_static, scales, quants
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    expected = run()
    static_out = torch.empty_like(expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out.copy_(run())
    torch.cuda.synchronize()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_out, expected, rtol=0.0, atol=0.0)

    x_static.normal_(generator=generator)
    ids_static.copy_(
        torch.randint(0, 16, (32, 8), device="cuda", generator=generator)
    )
    expected2 = run()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_out, expected2, rtol=0.0, atol=0.0)
