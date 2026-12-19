"""Tests for the fused attention-side scalings (L2 clip / RMS norm)."""

from __future__ import annotations

import pytest
import torch

from kernels.attn_scale import l2_clip, rms_norm

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA-capable GPU is required"
)

_CLIP_EPS = 1e-6


def _ref_l2_clip(x, threshold):
    norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    scale = torch.clamp(threshold / (norms + _CLIP_EPS), max=1.0)
    return x * scale


def _ref_rms(x, eps):
    return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)


@requires_cuda
@pytest.mark.parametrize("shape", [(24, 128), (8, 128), (24, 16), (1, 2304)])
@pytest.mark.parametrize("scale", [0.1, 10.0])
def test_l2_clip_matches_reference(shape, scale):
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(*shape, generator=g) * scale).cuda()
    got = l2_clip(x, 22.627, _CLIP_EPS)
    ref = _ref_l2_clip(x, 22.627)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


@requires_cuda
def test_l2_clip_bf16_output():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(24, 128, generator=g).cuda() * 10
    got = l2_clip(x, 22.627, _CLIP_EPS, out_bf16=True)
    assert got.dtype == torch.bfloat16
    ref = _ref_l2_clip(x, 22.627).to(torch.bfloat16)
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)


@requires_cuda
@pytest.mark.parametrize("shape", [(8, 128), (24, 16)])
@pytest.mark.parametrize("out_bf16", [False, True])
def test_rms_norm_matches_reference(shape, out_bf16):
    g = torch.Generator().manual_seed(2)
    x = torch.randn(*shape, generator=g).cuda()
    got = rms_norm(x, 1e-6, out_bf16=out_bf16)
    ref = _ref_rms(x, 1e-6)
    if out_bf16:
        assert got.dtype == torch.bfloat16
        ref = ref.to(torch.bfloat16)
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)
