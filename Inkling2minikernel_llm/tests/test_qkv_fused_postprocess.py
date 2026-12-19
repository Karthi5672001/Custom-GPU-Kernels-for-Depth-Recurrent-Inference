"""Tests for the fused QKV projection + postprocess kernel."""

from __future__ import annotations

import pytest
import torch

from kernels.loop_qkv_projection import loop_qkv_projection_reference
from kernels.qkv_fused_postprocess import fused_qkv_projection_postprocess
from kernels.qkv_stream_inverse_rms import qkv_stream_inverse_rms
from loop.contract import CONTRACT

D = CONTRACT.hidden_size
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)


def _rand(shape, dtype, seed, scale=1.0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return (
        torch.randn(shape, generator=generator, dtype=torch.float32) * scale
    ).to(dtype).cuda()


def _plain_postprocess(packed, v_weight, threshold=22.627416610717773):
    num_tokens = packed.shape[0]

    def clip(t):
        norms = torch.sqrt((t.float() ** 2).sum(dim=-1, keepdim=True))
        scale = torch.clamp(
            threshold / norms.clamp_min(1e-6), max=1.0
        )
        return (t.float() * scale).to(packed.dtype)

    q = clip(packed[:, :3072].view(num_tokens, 24, 128))
    k = clip(packed[:, 3072:4096].view(num_tokens, 8, 128))
    v = packed[:, 4096:].view(num_tokens, 8, 128).float()
    v = v * torch.rsqrt((v * v).mean(dim=-1, keepdim=True) + 1e-6)
    if v_weight is not None:
        v = v * v_weight.float()
    return q, k, v.to(packed.dtype)


def _case(num_tokens, dtype, seed):
    streams = torch.stack(
        [_rand((num_tokens, D), dtype, seed + s) for s in range(3)], dim=1
    ).contiguous()
    inv = qkv_stream_inverse_rms(streams)
    norm_weights = [
        _rand((D,), dtype, seed + 10 + s, 0.1) + 1.0 for s in range(3)
    ]
    weights = [
        _rand((D, CONTRACT.q_width), dtype, seed + 20, 1.0 / D**0.5),
        _rand((D, CONTRACT.k_width), dtype, seed + 21, 1.0 / D**0.5),
        _rand((D, CONTRACT.v_width), dtype, seed + 22, 1.0 / D**0.5),
    ]
    v_weight = _rand((128,), dtype, seed + 30, 0.1) + 1.0
    return streams, inv, norm_weights, weights, v_weight


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("num_tokens", [1, 17, 128])
@pytest.mark.parametrize("use_v_weight", [True, False])
def test_fused_matches_unfused_reference(num_tokens, dtype, use_v_weight):
    streams, inv, norm_weights, weights, v_weight = _case(
        num_tokens, dtype, seed=100
    )
    if not use_v_weight:
        v_weight = None

    q, k, v = fused_qkv_projection_postprocess(
        streams,
        inv,
        norm_weights[0],
        norm_weights[1],
        norm_weights[2],
        weights[0],
        weights[1],
        weights[2],
        v_weight,
    )

    packed_ref = loop_qkv_projection_reference(
        streams[:, 0], streams[:, 1], streams[:, 2],
        inv[:, 0], inv[:, 1], inv[:, 2],
        norm_weights[0], norm_weights[1], norm_weights[2],
        weights[0], weights[1], weights[2],
    )
    exp_q, exp_k, exp_v = _plain_postprocess(packed_ref, v_weight)

    assert q.shape == (num_tokens, 24, 128)
    assert k.shape == (num_tokens, 8, 128)
    assert v.shape == (num_tokens, 8, 128)
    rtol = 2e-2 if dtype == torch.bfloat16 else 1e-2
    atol = 2e-2 if dtype == torch.bfloat16 else 1e-2
    torch.testing.assert_close(q, exp_q, rtol=rtol, atol=atol)
    torch.testing.assert_close(k, exp_k, rtol=rtol, atol=atol)
    torch.testing.assert_close(v, exp_v, rtol=rtol, atol=atol)


def _rand_q4k(rows, in_dim, seed):
    g = torch.Generator().manual_seed(seed)
    blocks = in_dim // 256
    return (
        torch.randint(0, 256, (rows, blocks, 128), dtype=torch.uint8, generator=g),
        torch.randint(0, 64, (rows, blocks, 8), dtype=torch.uint8, generator=g),
        torch.randint(0, 64, (rows, blocks, 8), dtype=torch.uint8, generator=g),
        (torch.rand(rows, blocks, generator=g) * 0.01 + 0.001).half(),
        (torch.rand(rows, blocks, generator=g) * 0.01).half(),
    )


def _dequant_q4k(qs, sc, mn, d, dmin):
    out, blocks = qs.shape[0], qs.shape[1]
    lo = (qs & 0xF).float().reshape(out, blocks, 4, 32)
    hi = (qs >> 4).float().reshape(out, blocks, 4, 32)
    vals = torch.stack([lo, hi], dim=3).reshape(out, blocks, 8, 32)
    s = d.float()[:, :, None] * sc.float()
    m = dmin.float()[:, :, None] * mn.float()
    return (vals * s[:, :, :, None] - m[:, :, :, None]).reshape(out, -1)


@requires_cuda
def test_t1_q4k_weight_stream_matches_bf16():
    streams, inv, norm_weights, _, v_weight = _case(
        1, torch.bfloat16, seed=300
    )
    widths = (CONTRACT.q_width, CONTRACT.k_width, CONTRACT.v_width)
    parts = [_rand_q4k(w, D, seed=400 + i) for i, w in enumerate(widths)]
    qkv_q4k = tuple(
        torch.cat([p[i] for p in parts], dim=0).cuda() for i in range(5)
    )
    # Same values as bf16 weights [in, out] for the reference path.
    weights = [
        _dequant_q4k(*p).T.contiguous().bfloat16().cuda() for p in parts
    ]

    ref = fused_qkv_projection_postprocess(
        streams, inv, *norm_weights, *weights, v_weight
    )
    got = fused_qkv_projection_postprocess(
        streams, inv, *norm_weights, *weights, v_weight, qkv_q4k=qkv_q4k
    )
    for a, b in zip(got, ref):
        torch.testing.assert_close(a, b, rtol=2e-2, atol=2e-2)


def test_fused_requires_cuda():
    streams = torch.randn((1, 3, D))
    inv = torch.ones((1, 3))
    norms = [torch.ones((D,)) for _ in range(3)]
    weights = [
        torch.randn((D, CONTRACT.q_width)),
        torch.randn((D, CONTRACT.k_width)),
        torch.randn((D, CONTRACT.v_width)),
    ]
    with pytest.raises(ValueError):
        fused_qkv_projection_postprocess(
            streams, inv, norms[0], norms[1], norms[2],
            weights[0], weights[1], weights[2],
        )


@requires_cuda
def test_fused_rejects_invalid_inputs():
    streams, inv, norm_weights, weights, v_weight = _case(
        4, torch.float32, seed=200
    )
    with pytest.raises(ValueError):
        fused_qkv_projection_postprocess(
            streams[:, :2], inv, norm_weights[0], norm_weights[1],
            norm_weights[2], weights[0], weights[1], weights[2], v_weight,
        )
    with pytest.raises(TypeError):
        fused_qkv_projection_postprocess(
            streams, inv.to(torch.bfloat16), norm_weights[0],
            norm_weights[1], norm_weights[2],
            weights[0], weights[1], weights[2], v_weight,
        )
