"""Tests for the grouped Q8_0 expert GEMM kernel."""

from __future__ import annotations

import os

import pytest
import torch

from kernels.q8_grouped_gemm import q8_grouped_expert_gemm
from reference.gguf_loader import GGUFLoader

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)


def _synthetic(num_experts=16, out_dim=384, in_dim=256, seed=0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    # Realistic Q8 scales: block max/127 for weights with std ~0.02.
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
@pytest.mark.parametrize("num_tokens", [1, 8, 128])
def test_grouped_gemm_matches_dequantized(num_tokens):
    scales_cpu, quants_cpu = _synthetic(seed=num_tokens)
    scales = scales_cpu.cuda()
    quants = quants_cpu.cuda()
    generator = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(
        (num_tokens, 256), generator=generator
    ).cuda().to(torch.bfloat16)
    expert_ids = torch.randint(
        0, 16, (num_tokens, 8), generator=generator
    ).cuda()

    output = q8_grouped_expert_gemm(x, expert_ids, scales, quants)
    expected = _reference(x, expert_ids, scales, quants)

    assert output.shape == (num_tokens, 8, 384)
    # Kernel dequantizes tiles to BF16 for tl.dot: input rounding gives
    # ~0.5% error vs the FP32 dequantized reference at these scales.
    torch.testing.assert_close(output, expected, rtol=1e-2, atol=1e-2)


@requires_cuda
def test_grouped_gemm_repeated_expert_ids():
    scales_cpu, quants_cpu = _synthetic(seed=7)
    scales = scales_cpu.cuda()
    quants = quants_cpu.cuda()
    x = torch.randn((4, 256), device="cuda", dtype=torch.bfloat16)
    expert_ids = torch.full((4, 8), 5, device="cuda", dtype=torch.int64)

    output = q8_grouped_expert_gemm(x, expert_ids, scales, quants)
    expected = _reference(x, expert_ids, scales, quants)
    torch.testing.assert_close(output, expected, rtol=1e-2, atol=1e-2)


def test_grouped_gemm_requires_cuda():
    scales, quants = _synthetic()
    with pytest.raises(ValueError):
        q8_grouped_expert_gemm(
            torch.randn(1, 256),
            torch.zeros((1, 8), dtype=torch.int64),
            scales,
            quants,
        )


@requires_cuda
def test_grouped_gemm_rejects_invalid_inputs():
    scales_cpu, quants_cpu = _synthetic(seed=8)
    scales = scales_cpu.cuda()
    quants = quants_cpu.cuda()
    x = torch.randn((2, 256), device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros((2, 8), device="cuda", dtype=torch.int64)

    with pytest.raises(ValueError):
        q8_grouped_expert_gemm(x, ids[:1], scales, quants)
    with pytest.raises(TypeError):
        q8_gemv_dtype = q8_grouped_expert_gemm
        q8_gemv_dtype(x, ids, scales.float(), quants)
    out_of_range = ids.clone()
    out_of_range[0, 0] = 16
    with pytest.raises(ValueError):
        q8_grouped_expert_gemm(x, out_of_range, scales, quants)


@pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q8_0 GGUF to run",
)
def test_grouped_gemm_real_experts():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    scales, quants = loader.q8_matrix(
        "blk.6.ffn_gate_up_exps.weight", 0, 128
    )
    scales = scales.reshape(128, 2304, 72).cuda()
    quants = quants.reshape(128, 2304, 72, 32).cuda()
    x = torch.randn((8, 2304), device="cuda", dtype=torch.bfloat16)
    expert_ids = torch.randint(
        0, 128, (8, 8), device="cuda", generator=torch.Generator(device="cpu").manual_seed(0)
    )

    output = q8_grouped_expert_gemm(x, expert_ids, scales, quants)
    weights = (
        quants.float() * scales.float().unsqueeze(-1)
    ).reshape(128, 2304, 2304)
    expected = torch.empty_like(output)
    for t in range(8):
        for s in range(8):
            expected[t, s] = weights[expert_ids[t, s]] @ x[t].float()
    torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)
