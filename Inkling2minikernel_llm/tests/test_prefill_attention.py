"""Tests for the batched flash-style prefill attention kernel."""

from __future__ import annotations

import math

import pytest
import torch

from kernels.decode_attention import decode_attention
from kernels.prefill_attention import prefill_attention

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)


def _eager_reference(q, keys, values, rel, table, sink, qpos, kpos,
                     sliding, window):
    """Mirror of the port's CPU eager batched attention branch."""
    T, H, D = q.shape
    kv_heads = keys.shape[0]
    group = H // kv_heads
    keys_e = keys.repeat_interleave(group, dim=0)
    values_e = values.repeat_interleave(group, dim=0)
    scores = torch.einsum("bhd,hsd->bhs", q, keys_e) / math.sqrt(D)
    distances = qpos.unsqueeze(1) - kpos.unsqueeze(0)
    extent = table.shape[0]
    bias_index = distances.clamp(0, extent - 1)
    bias = torch.einsum("bhd,bsd->bhs", rel, table[bias_index])
    bias = torch.where(
        (distances < extent).unsqueeze(1), bias, torch.zeros_like(bias)
    )
    scores = scores + bias
    visible = distances >= 0
    if sliding:
        visible = visible & (distances < window)
    scores = torch.where(
        visible.unsqueeze(1), scores, torch.full_like(scores, -float("inf"))
    )
    peak = torch.maximum(scores.amax(dim=-1), sink)
    exp_scores = torch.exp(scores - peak.unsqueeze(-1))
    exp_scores = torch.where(
        visible.unsqueeze(1), exp_scores, torch.zeros_like(exp_scores)
    )
    denom = exp_scores.sum(dim=-1) + torch.exp(sink - peak)
    probs = exp_scores / denom.unsqueeze(-1)
    return torch.einsum("bhs,hsd->bhd", probs, values_e)


def _case(T=37, S=53, H=4, KV=2, D=64, R=32, extent=64, seed=0, dtype=torch.float32):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(T, H, D, generator=g).cuda().to(dtype)
    keys = torch.randn(KV, S, D, generator=g).cuda().to(dtype) / 4
    values = torch.randn(KV, S, D, generator=g).cuda().to(dtype)
    rel = torch.randn(T, H, R, generator=g).cuda().to(dtype) / 4
    table = torch.randn(extent, R, generator=g).cuda().to(dtype) / 4
    sink = torch.randn(T, H, generator=g).cuda().to(dtype)
    qpos = torch.arange(100, 100 + T, device="cuda")
    kpos = torch.arange(100 + T - S, 100 + T, device="cuda")
    return q, keys, values, rel, table, sink, qpos, kpos


@requires_cuda
@pytest.mark.parametrize("sliding", [True, False])
@pytest.mark.parametrize("rounding", ["fp32", "bf16"])
def test_prefill_matches_eager(sliding, rounding):
    args = _case()
    q, keys, values, rel, table, sink, qpos, kpos = args
    expected = _eager_reference(
        q, keys, values, rel, table, sink, qpos, kpos, sliding, 16
    )
    out = prefill_attention(
        q, keys, values, rel, table, sink, qpos, kpos,
        sliding=sliding, window=16, rounding=rounding,
    )
    tol = dict(rtol=1e-4, atol=1e-4) if rounding == "fp32" else dict(
        rtol=2e-2, atol=2e-2
    )
    torch.testing.assert_close(out, expected, **tol)


@requires_cuda
@pytest.mark.parametrize("rounding", ["fp32", "bf16"])
def test_prefill_matches_decode_kernel(rounding):
    args = _case(T=64, S=96, H=12, KV=4, D=192, R=128, extent=256, seed=1)
    q, keys, values, rel, table, sink, qpos, kpos = args
    expected = decode_attention(
        q, keys, values, rel, table, sink, qpos, kpos,
        sliding=True, window=128, rounding=rounding,
    )
    out = prefill_attention(
        q, keys, values, rel, table, sink, qpos, kpos,
        sliding=True, window=128, rounding=rounding,
    )
    tol = dict(rtol=1e-4, atol=1e-4) if rounding == "fp32" else dict(
        rtol=2e-2, atol=2e-2
    )
    torch.testing.assert_close(out, expected, **tol)


@requires_cuda
def test_prefill_window_skip_matches_no_skip():
    # Long-context sliding case: queries near position 5000, window 64;
    # skipping KV blocks before the window must not change results.
    T, S, H, KV, D, R, extent = 48, 512, 4, 2, 64, 32, 128
    g = torch.Generator(device="cpu").manual_seed(3)
    q = torch.randn(T, H, D, generator=g).cuda()
    keys = torch.randn(KV, S, D, generator=g).cuda() / 4
    values = torch.randn(KV, S, D, generator=g).cuda()
    rel = torch.randn(T, H, R, generator=g).cuda() / 4
    table = torch.randn(extent, R, generator=g).cuda() / 4
    sink = torch.randn(T, H, generator=g).cuda()
    qpos = torch.arange(5000, 5000 + T, device="cuda")
    kpos = torch.arange(5000 + T - S, 5000 + T, device="cuda")

    skipped = prefill_attention(
        q, keys, values, rel, table, sink, qpos, kpos,
        sliding=True, window=64, rounding="fp32",
        skip_window_blocks=True,
    )
    full = prefill_attention(
        q, keys, values, rel, table, sink, qpos, kpos,
        sliding=True, window=64, rounding="fp32",
        skip_window_blocks=False,
    )
    torch.testing.assert_close(skipped, full, rtol=1e-4, atol=1e-4)


@requires_cuda
def test_prefill_rejects_bad_inputs():
    args = _case(T=8, S=8)
    q, keys, values, rel, table, sink, qpos, kpos = args
    with pytest.raises(ValueError):
        prefill_attention(
            q, keys, values, rel, table, sink, qpos, kpos,
            rounding="fp16",
        )
    with pytest.raises(ValueError):
        prefill_attention(
            q, keys, values, rel, table, sink, qpos[:-1], kpos,
        )
