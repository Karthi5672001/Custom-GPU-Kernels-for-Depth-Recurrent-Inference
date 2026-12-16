"""Tests for the grouped Q8_0 expert GEMM kernel."""

from __future__ import annotations

import os

import pytest
import torch

from kernels.q8_grouped_gemm import (
    _BLOCK_K,
    _grouped_metadata,
    _q8_grouped_staticmeta_kernel,
    q8_grouped_expert_gemm,
)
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


@requires_cuda
def test_staticmeta_kernel_kmask_handles_indivisible_blocks():
    # NUM_BLOCKS=36 with BLOCK_KB=8: the last K group is partial.
    # Direct launch with NEEDS_KMASK=True must match the reference
    # (previously this configuration read out of bounds).
    scales_cpu, quants_cpu = _synthetic(
        num_experts=16, out_dim=128, in_dim=1152, seed=21
    )
    scales = scales_cpu.cuda()
    quants = quants_cpu.cuda()
    generator = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn((32, 1152), generator=generator).cuda().to(torch.bfloat16)
    expert_ids = torch.randint(
        0, 16, (32, 8), generator=generator
    ).cuda()
    expert_ids_all, offsets, order = _grouped_metadata(
        expert_ids.reshape(-1), 16, x.device
    )
    out = torch.empty((32, 8, 128), device="cuda", dtype=torch.float32)
    block_out, block_tokens = 64, 32
    num_token_blocks_max = (32 * 8 + block_tokens - 1) // block_tokens
    grid_z = max(1, min(4, num_token_blocks_max))
    grid = (16, (128 + block_out - 1) // block_out, grid_z)
    _q8_grouped_staticmeta_kernel[grid](
        x, scales, quants, expert_ids_all, offsets, order, out,
        x.stride(0), scales.stride(0), quants.stride(0), quants.stride(1),
        out.stride(0), out.stride(1),
        IN_DIM=1152, OUT_DIM=128, NUM_BLOCKS=36, NUM_SLOTS=8,
        NUM_TOKEN_BLOCKS_MAX=num_token_blocks_max, GRID_Z=grid_z,
        BLOCK_OUT=block_out, BLOCK_TOKENS=block_tokens,
        BLOCK_K=_BLOCK_K, BLOCK_KB=8, NEEDS_KMASK=True,
        weights_ptr=x, stride_w_row=0,
        WEIGHTED_SUM=False, ROUND_BF16=False, SWIZZLE_GRID=False,
        num_warps=4, num_stages=2,
    )
    expected = _reference(x, expert_ids, scales, quants)
    torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)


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
