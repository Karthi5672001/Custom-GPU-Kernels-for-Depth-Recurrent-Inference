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


@requires_cuda
@pytest.mark.parametrize("kv_splits", [1, 4])
def test_kv_offsets_match_per_sequence_calls(kv_splits):
    """Batched decode: each token reads only its own KV region."""
    torch.manual_seed(0)
    kv_heads, heads, dim, rel_len = 8, 24, 128, 16
    len_a, len_b = 40, 24
    block_d = dim
    keys_a = torch.randn(
        kv_heads, len_a, dim, device="cuda", dtype=torch.bfloat16
    )
    values_a = torch.randn_like(keys_a)
    keys_b = torch.randn(
        kv_heads, len_b, dim, device="cuda", dtype=torch.bfloat16
    )
    values_b = torch.randn_like(keys_b)
    keys = torch.cat([keys_a, keys_b], dim=1)
    values = torch.cat([values_a, values_b], dim=1)
    key_positions = torch.cat(
        [torch.arange(len_a), torch.arange(len_b)]
    ).cuda()
    q = torch.randn(2, heads, dim, device="cuda", dtype=torch.bfloat16)
    rel = torch.randn(2, heads, rel_len, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(2, heads, device="cuda", dtype=torch.bfloat16)
    table = torch.randn(1024, rel_len, device="cuda", dtype=torch.bfloat16)
    qpos = torch.tensor([len_a - 1, len_b - 1], device="cuda")
    offsets = torch.tensor([0, len_a], dtype=torch.int64, device="cuda")
    lens = torch.tensor([len_a, len_b], dtype=torch.int64, device="cuda")

    got = decode_attention(
        q, keys, values, rel, table, sink, qpos, key_positions,
        sliding=False, window=1024, rounding="bf16", window_skip=False,
        kv_splits=kv_splits, kv_offsets=offsets, kv_lens=lens,
    )
    ref_a = decode_attention(
        q[0:1], keys_a, values_a, rel[0:1], table, sink[0:1], qpos[0:1],
        torch.arange(len_a, device="cuda"), sliding=False, window=1024,
        rounding="bf16", window_skip=False, kv_splits=kv_splits,
    )
    ref_b = decode_attention(
        q[1:2], keys_b, values_b, rel[1:2], table, sink[1:2], qpos[1:2],
        torch.arange(len_b, device="cuda"), sliding=False, window=1024,
        rounding="bf16", window_skip=False, kv_splits=kv_splits,
    )
    torch.testing.assert_close(got[0], ref_a[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(got[1], ref_b[0], rtol=0.0, atol=0.0)


@requires_cuda
@pytest.mark.parametrize("kv_splits", [1, 4])
def test_kv_offsets_match_per_sequence_calls_q8(kv_splits):
    """Batched decode regions are exact for Q8_0 KV as well."""
    from kernels.kv_q8 import quantize_kv

    torch.manual_seed(0)
    kv_heads, heads, dim, rel_len = 8, 24, 128, 16
    len_a, len_b = 40, 24
    keys_a = torch.randn(
        kv_heads, len_a, dim, device="cuda", dtype=torch.bfloat16
    )
    values_a = torch.randn_like(keys_a)
    keys_b = torch.randn(
        kv_heads, len_b, dim, device="cuda", dtype=torch.bfloat16
    )
    values_b = torch.randn_like(keys_b)
    keys = torch.cat([keys_a, keys_b], dim=1)
    values = torch.cat([values_a, values_b], dim=1)
    kq = torch.zeros(keys.shape, dtype=torch.int8, device="cuda")
    vq = torch.zeros_like(kq)
    ks = torch.zeros(kv_heads, keys.shape[1], dim // 32, device="cuda")
    vs = torch.zeros_like(ks)
    pos_all = torch.arange(keys.shape[1], device="cuda")
    quantize_kv(keys, pos_all, kq, ks)
    quantize_kv(values, pos_all, vq, vs)
    key_positions = torch.cat(
        [torch.arange(len_a), torch.arange(len_b)]
    ).cuda()
    q = torch.randn(2, heads, dim, device="cuda", dtype=torch.bfloat16)
    rel = torch.randn(2, heads, rel_len, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(2, heads, device="cuda", dtype=torch.bfloat16)
    table = torch.randn(1024, rel_len, device="cuda", dtype=torch.bfloat16)
    qpos = torch.tensor([len_a - 1, len_b - 1], device="cuda")
    offsets = torch.tensor([0, len_a], dtype=torch.int64, device="cuda")
    lens = torch.tensor([len_a, len_b], dtype=torch.int64, device="cuda")

    got = decode_attention(
        q, kq, vq, rel, table, sink, qpos, key_positions,
        sliding=False, window=1024, rounding="bf16", window_skip=False,
        key_scales=ks, value_scales=vs, kv_splits=kv_splits,
        kv_offsets=offsets, kv_lens=lens,
    )
    for row, (kt, vt, ktgt) in enumerate(
        ((keys_a, values_a, kq[:, :len_a]), (keys_b, values_b, kq[:, len_a:]))
    ):
        kq_s = torch.zeros(kt.shape, dtype=torch.int8, device="cuda")
        vq_s = torch.zeros_like(kq_s)
        ks_s = torch.zeros(kv_heads, kt.shape[1], dim // 32, device="cuda")
        vs_s = torch.zeros_like(ks_s)
        pos_s = torch.arange(kt.shape[1], device="cuda")
        quantize_kv(kt, pos_s, kq_s, ks_s)
        quantize_kv(vt, pos_s, vq_s, vs_s)
        ref = decode_attention(
            q[row : row + 1], kq_s, vq_s, rel[row : row + 1], table,
            sink[row : row + 1], qpos[row : row + 1],
            torch.arange(kt.shape[1], device="cuda"),
            sliding=False, window=1024, rounding="bf16", window_skip=False,
            key_scales=ks_s, value_scales=vs_s, kv_splits=kv_splits,
        )
        torch.testing.assert_close(got[row], ref[0], rtol=0.0, atol=0.0)
