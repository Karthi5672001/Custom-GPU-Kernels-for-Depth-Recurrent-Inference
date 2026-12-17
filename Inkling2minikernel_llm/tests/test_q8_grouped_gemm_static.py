"""Tests for the static-shape Q8_0 grouped expert GEMM (decode)."""

from __future__ import annotations

import pytest
import torch

from kernels.q8_grouped_gemm import q8_grouped_expert_gemm
from kernels.q8_grouped_gemm_static import q8_grouped_expert_gemm_static

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)


def _synthetic(num_experts=16, out_dim=384, in_dim=256, seed=0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    scales = (
        torch.rand(num_experts, out_dim, in_dim // 32, generator=generator)
        * 0.001
        + 0.0003
    ).to(torch.float16)
    quants = torch.randint(
        -127, 128, (num_experts, out_dim, in_dim // 32, 32),
        generator=generator,
    ).to(torch.int8)
    return scales, quants


def _reference(x, expert_ids, scales, quants):
    weights = (
        quants.float() * scales.float().unsqueeze(-1)
    ).reshape(scales.shape[0], scales.shape[1], -1)
    out = torch.empty(
        (x.shape[0], expert_ids.shape[1], scales.shape[1]),
        device=x.device,
        dtype=torch.float32,
    )
    for t in range(x.shape[0]):
        for s in range(expert_ids.shape[1]):
            out[t, s] = weights[expert_ids[t, s]] @ x[t].float()
    return out


@requires_cuda
@pytest.mark.parametrize("splits", [2, 4, 8])
def test_split_k_matches_plain(splits):
    scales_cpu, quants_cpu = _synthetic(seed=11)
    scales, quants = scales_cpu.cuda(), quants_cpu.cuda()
    generator = torch.Generator(device="cpu").manual_seed(0)
    x = (
        torch.randn((1, 256), generator=generator)
        .cuda()
        .to(torch.bfloat16)
    )
    expert_ids = torch.randint(
        0, 16, (1, 8), generator=generator
    ).cuda()
    plain = q8_grouped_expert_gemm_static(x, expert_ids, scales, quants)
    split = q8_grouped_expert_gemm_static(
        x, expert_ids, scales, quants, splits=splits
    )
    torch.testing.assert_close(split, plain, rtol=2e-2, atol=2e-2)
    reference = _reference(x, expert_ids, scales, quants)
    torch.testing.assert_close(split, reference, rtol=2e-2, atol=2e-2)


@requires_cuda
def test_weighted_epilogue_matches_reference():
    # row_weights epilogue: round_bf16(acc) * w per (token, slot) row.
    scales_cpu, quants_cpu = _synthetic(seed=21)
    scales, quants = scales_cpu.cuda(), quants_cpu.cuda()
    generator = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn((4, 256), generator=generator).cuda().to(torch.bfloat16)
    expert_ids = torch.randint(0, 16, (4, 8), generator=generator).cuda()
    w = torch.rand((32,), generator=generator).cuda()
    out = q8_grouped_expert_gemm_static(
        x, expert_ids, scales, quants, row_weights=w, round_bf16=True
    )
    plain = q8_grouped_expert_gemm_static(x, expert_ids, scales, quants)
    expected = plain.to(torch.bfloat16).float() * w.reshape(4, 8, 1)
    torch.testing.assert_close(out, expected, rtol=0.0, atol=0.0)


@requires_cuda
@pytest.mark.parametrize("num_tokens", [1, 8, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_static_matches_dequantized(num_tokens, dtype):
    scales_cpu, quants_cpu = _synthetic(seed=num_tokens)
    scales = scales_cpu.cuda()
    quants = quants_cpu.cuda()
    generator = torch.Generator(device="cpu").manual_seed(0)
    x = (
        torch.randn((num_tokens, 256), generator=generator)
        .cuda()
        .to(dtype)
    )
    expert_ids = torch.randint(
        0, 16, (num_tokens, 8), generator=generator
    ).cuda()

    output = q8_grouped_expert_gemm_static(x, expert_ids, scales, quants)
    expected = _reference(x, expert_ids, scales, quants)

    assert output.shape == (num_tokens, 8, 384)
    # FP32 FMA accumulation: close to the FP32 dequantized reference
    # up to summation order only.
    torch.testing.assert_close(output, expected, rtol=1e-3, atol=1e-3)


@requires_cuda
def test_static_matches_grouped_kernel_decode_shape():
    scales_cpu, quants_cpu = _synthetic(
        num_experts=128, out_dim=2304, in_dim=2304, seed=3
    )
    scales = scales_cpu.cuda()
    quants = quants_cpu.cuda()
    x = torch.randn((1, 2304), device="cuda", dtype=torch.bfloat16)
    expert_ids = torch.randperm(128, device="cuda")[:8].reshape(1, 8)

    static_out = q8_grouped_expert_gemm_static(
        x, expert_ids, scales, quants
    )
    grouped_out = q8_grouped_expert_gemm(x, expert_ids, scales, quants)
    expected = _reference(x, expert_ids, scales, quants)

    # Static kernel accumulates in FP32: essentially exact.
    torch.testing.assert_close(
        static_out, expected, rtol=1e-4, atol=1e-4
    )
    # Grouped kernel rounds dequantized tiles to BF16 for tl.dot;
    # near-cancellation outputs deviate more in relative terms.
    torch.testing.assert_close(
        grouped_out, expected, rtol=3e-2, atol=3e-2
    )


@requires_cuda
def test_static_is_cuda_graph_capturable():
    scales_cpu, quants_cpu = _synthetic(seed=11)
    scales = scales_cpu.cuda()
    quants = quants_cpu.cuda()
    generator = torch.Generator(device="cuda").manual_seed(0)
    x_static = torch.randn((1, 256), device="cuda", generator=generator)
    ids_static = torch.randint(
        0, 16, (1, 8), device="cuda", generator=generator
    )

    def run():
        return q8_grouped_expert_gemm_static(
            x_static, ids_static, scales, quants
        )

    # Warm up (compile + pool allocations) on a side stream.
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

    # New input values (same buffers/shapes): replay must track eager.
    x_static.normal_(generator=generator)
    ids_static.copy_(
        torch.randint(0, 16, (1, 8), device="cuda", generator=generator)
    )
    expected2 = run()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_out, expected2, rtol=0.0, atol=0.0)


@requires_cuda
def test_static_rejects_bad_inputs():
    scales_cpu, quants_cpu = _synthetic()
    scales = scales_cpu.cuda()
    quants = quants_cpu.cuda()
    x = torch.randn((2, 256), device="cuda")

    with pytest.raises(TypeError):
        q8_grouped_expert_gemm_static(
            x,
            torch.zeros((2, 8), device="cuda", dtype=torch.int64),
            scales.float(),
            quants,
        )
    with pytest.raises(ValueError):
        q8_grouped_expert_gemm_static(
            x,
            torch.zeros((3, 8), device="cuda", dtype=torch.int64),
            scales,
            quants,
        )
