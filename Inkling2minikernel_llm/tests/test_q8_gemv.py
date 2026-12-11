"""Tests for the Q8_0 GEMV kernel and loader block access."""

from __future__ import annotations

import os

import pytest
import torch

from kernels.q8_gemv import q8_gemv
from reference.gguf_loader import GGUFLoader

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)


def _synthetic_q8(out_dim, in_dim, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    scales = (
        torch.randn(out_dim, in_dim // 32, generator=generator) * 0.02
    ).to(torch.float16)
    quants = torch.randint(
        -127, 128, (out_dim, in_dim // 32, 32), generator=generator
    ).to(torch.int8)
    return scales, quants


def _dequant_reference(x, scales, quants):
    weights = (
        quants.float() * scales.float().unsqueeze(-1)
    ).reshape(scales.shape[0], -1)
    return x.float() @ weights.T


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 4, 128])
def test_q8_gemv_matches_dequantized_matmul(num_tokens, dtype):
    scales_cpu, quants_cpu = _synthetic_q8(384, 256, seed=num_tokens)
    scales = scales_cpu.cuda()
    quants = quants_cpu.cuda()
    generator = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(
        (num_tokens, 256), generator=generator
    ).cuda().to(dtype)

    output = q8_gemv(x, scales, quants)
    expected = _dequant_reference(x, scales, quants)

    assert output.shape == (num_tokens, 384)
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-4)


@requires_cuda
def test_q8_gemv_real_expert_shape():
    scales_cpu, quants_cpu = _synthetic_q8(2304, 2304, seed=42)
    scales = scales_cpu.cuda()
    quants = quants_cpu.cuda()
    x = torch.randn((1, 2304), device="cuda", dtype=torch.bfloat16)

    output = q8_gemv(x, scales, quants)
    expected = _dequant_reference(x, scales, quants)
    torch.testing.assert_close(output, expected, rtol=2e-3, atol=1e-3)


@requires_cuda
@pytest.mark.parametrize("splits", [1, 2, 4, 8])
def test_q8_gemv_explicit_splits_match(splits):
    scales_cpu, quants_cpu = _synthetic_q8(128, 256, seed=99)
    scales = scales_cpu.cuda()
    quants = quants_cpu.cuda()
    x = torch.randn((1, 256), device="cuda", dtype=torch.bfloat16)

    output = q8_gemv(x, scales, quants, splits=splits)
    expected = _dequant_reference(x, scales, quants)
    torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-4)


def test_q8_gemv_requires_cuda():
    scales, quants = _synthetic_q8(32, 64, seed=1)
    with pytest.raises(ValueError):
        q8_gemv(torch.randn(1, 64), scales, quants)


@requires_cuda
def test_q8_gemv_rejects_invalid_inputs():
    scales, quants = _synthetic_q8(64, 128, seed=2)
    x = torch.randn((2, 128), device="cuda", dtype=torch.bfloat16)

    with pytest.raises(ValueError):
        q8_gemv(x, scales.cuda(), quants[:, :2].cuda())
    with pytest.raises(TypeError):
        q8_gemv(x.float(), scales.cuda().float(), quants.cuda())
    with pytest.raises(TypeError):
        q8_gemv(x, scales.cuda(), quants.cuda().float())
    with pytest.raises(ValueError):
        q8_gemv(
            torch.randn((2, 100), device="cuda", dtype=torch.bfloat16),
            scales.cuda(),
            quants.cuda(),
        )


@pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q8_0 GGUF to run",
)
def test_q8_gemv_real_expert_slice():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    scales, quants = loader.q8_matrix(
        "blk.6.ffn_gate_up_exps.weight", 3, 4
    )
    # One expert: [2304 out, 72 blocks]
    scales = scales.reshape(2304, 72).cuda()
    quants = quants.reshape(2304, 72, 32).cuda()
    x = torch.randn((1, 2304), device="cuda", dtype=torch.bfloat16)

    output = q8_gemv(x, scales, quants)
    dequantized = loader.tensor_outer_slice(
        "blk.6.ffn_gate_up_exps.weight", 3, 4
    )[0].cuda()
    expected = dequantized @ x.float().T
    torch.testing.assert_close(
        output.T, expected, rtol=1e-4, atol=1e-4
    )
