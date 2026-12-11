"""Tests for the decode attention kernel (rel bias + sink + SWA mask)."""

from __future__ import annotations

import math

import pytest
import torch

from kernels.decode_attention import decode_attention

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)


def _rand(shape, seed, scale=1.0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return (
        torch.randn(shape, generator=generator, dtype=torch.float32) * scale
    ).cuda().to(torch.bfloat16)


def _eager_attention(q, keys, values, rel, table, sink, qpos, kpos, sliding):
    num_tokens, heads, dim = q.shape
    kv_heads = keys.shape[0]
    group = heads // kv_heads
    keys_exp = keys.float().repeat_interleave(group, dim=0)
    values_exp = values.float().repeat_interleave(group, dim=0)
    scores = torch.einsum("thd,hsd->ths", q.float(), keys_exp) / math.sqrt(dim)
    distances = qpos[:, None] - kpos[None, :]
    idx = distances.clamp(0, table.shape[0] - 1)
    bias = torch.einsum("thd,tsd->ths", rel.float(), table.float()[idx])
    bias = torch.where(
        distances.unsqueeze(1) < table.shape[0],
        bias,
        torch.zeros_like(bias),
    )
    scores = scores + bias
    valid = distances >= 0
    if sliding:
        valid = valid & (distances < 1024)
    scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
    peak = torch.maximum(scores.amax(dim=-1), sink.float())
    exp_scores = torch.where(
        valid.unsqueeze(1),
        torch.exp(scores - peak.unsqueeze(-1)),
        torch.zeros_like(scores),
    )
    probs = exp_scores / (
        exp_scores.sum(dim=-1, keepdim=True)
        + torch.exp(sink.float() - peak).unsqueeze(-1)
    )
    return torch.einsum("ths,hsd->thd", probs, values_exp).to(q.dtype)


@requires_cuda
@pytest.mark.parametrize("sliding", [True, False])
@pytest.mark.parametrize("num_tokens,seq_len", [(1, 512), (1, 4096), (128, 128)])
def test_decode_attention_matches_eager(num_tokens, seq_len, sliding):
    q = _rand((num_tokens, 24, 128), seed=num_tokens + seq_len)
    keys = _rand((8, seq_len, 128), seed=1)
    values = _rand((8, seq_len, 128), seed=2)
    rel = _rand((num_tokens, 24, 16), seed=3, scale=0.1)
    table = _rand((1024, 16), seed=4, scale=0.1)
    sink = _rand((num_tokens, 24), seed=5)
    qpos = torch.arange(seq_len - num_tokens, seq_len, device="cuda")
    kpos = torch.arange(seq_len, device="cuda")

    output = decode_attention(
        q, keys, values, rel, table, sink, qpos, kpos, sliding=sliding
    )
    expected = _eager_attention(q, keys, values, rel, table, sink, qpos, kpos, sliding)

    assert output.shape == q.shape
    torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)


@requires_cuda
def test_decode_attention_sink_dominates():
    # Huge sink logit -> denominator dominated by sink -> context shrinks
    # toward zero relative to no-sink case.
    q = _rand((1, 24, 128), seed=10)
    keys = _rand((8, 64, 128), seed=11)
    values = _rand((8, 64, 128), seed=12)
    rel = torch.zeros((1, 24, 16), device="cuda", dtype=torch.bfloat16)
    table = torch.zeros((1024, 16), device="cuda", dtype=torch.bfloat16)
    qpos = torch.tensor([63], device="cuda")
    kpos = torch.arange(64, device="cuda")

    plain_sink = torch.zeros((1, 24), device="cuda", dtype=torch.bfloat16)
    huge_sink = torch.full((1, 24), 20.0, device="cuda", dtype=torch.bfloat16)

    plain = decode_attention(
        q, keys, values, rel, table, plain_sink, qpos, kpos, sliding=False
    )
    suppressed = decode_attention(
        q, keys, values, rel, table, huge_sink, qpos, kpos, sliding=False
    )
    assert suppressed.abs().max().item() < plain.abs().max().item() * 0.01


def test_decode_attention_requires_cuda():
    q = torch.randn((1, 24, 128))
    with pytest.raises(ValueError):
        decode_attention(
            q,
            torch.randn((8, 4, 128)),
            torch.randn((8, 4, 128)),
            torch.randn((1, 24, 16)),
            torch.randn((1024, 16)),
            torch.randn((1, 24)),
            torch.tensor([3]),
            torch.arange(4),
        )
