"""Tests for Q8_0 KV quantization and Q8 attention load paths."""

from __future__ import annotations

import pytest
import torch

from kernels.decode_attention import decode_attention
from kernels.kv_q8 import dequantize_kv, quantize_kv
from kernels.prefill_attention import prefill_attention
from tests.test_decode_attention import _eager_attention, _rand

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_quantize_kv_scales_and_error(dtype):
    heads, toks, dim, total = 8, 37, 128, 512
    generator = torch.Generator(device="cpu").manual_seed(0)
    x = (torch.randn(heads, toks, dim, generator=generator) * 3).cuda().to(dtype)
    positions = torch.randperm(total, generator=generator)[:toks].cuda()
    quants = torch.zeros(heads, total, dim, device="cuda", dtype=torch.int8)
    scales = torch.zeros(heads, total, dim // 32, device="cuda", dtype=torch.float32)
    quantize_kv(x, positions, quants, scales)

    xf = x.float().reshape(heads, toks, dim // 32, 32)
    expected_scales = xf.abs().amax(dim=-1) / 127.0
    got_scales = scales[:, positions]
    torch.testing.assert_close(got_scales, expected_scales, rtol=0.0, atol=0.0)

    deq = dequantize_kv(quants, scales)[:, positions]
    err = (deq - xf.reshape(heads, toks, dim)).abs()
    bound = (expected_scales / 2).repeat_interleave(32, dim=-1) * 1.001 + 1e-6
    assert bool((err <= bound).all()), f"max err {err.max()} exceeds scale/2 bound"
    # Untouched positions stay zero-scale.
    mask = torch.ones(total, dtype=torch.bool)
    mask[positions.cpu()] = False
    assert bool((scales[:, mask] == 0).all())


def _quantized_kv(keys, values):
    seq = keys.shape[1]
    positions = torch.arange(seq, device="cuda")
    kq = torch.zeros_like(keys, dtype=torch.int8)
    vq = torch.zeros_like(values, dtype=torch.int8)
    ks = torch.zeros(
        keys.shape[0], seq, keys.shape[2] // 32, device="cuda", dtype=torch.float32
    )
    vs = torch.zeros_like(ks)
    quantize_kv(keys, positions, kq, ks)
    quantize_kv(values, positions, vq, vs)
    return kq, vq, ks, vs


@requires_cuda
@pytest.mark.parametrize("sliding", [True, False])
@pytest.mark.parametrize("num_tokens,seq_len", [(1, 512), (128, 128)])
def test_decode_attention_q8_matches_eager_on_dequantized(sliding, num_tokens, seq_len):
    q = _rand((num_tokens, 24, 128), seed=num_tokens + seq_len)
    keys = _rand((8, seq_len, 128), seed=1)
    values = _rand((8, seq_len, 128), seed=2)
    rel = _rand((num_tokens, 24, 16), seed=3, scale=0.1)
    table = _rand((1024, 16), seed=4, scale=0.1)
    sink = _rand((num_tokens, 24), seed=5)
    qpos = torch.arange(seq_len - num_tokens, seq_len, device="cuda")
    kpos = torch.arange(seq_len, device="cuda")

    kq, vq, ks, vs = _quantized_kv(keys, values)
    output = decode_attention(
        q, kq, vq, rel, table, sink, qpos, kpos,
        sliding=sliding, key_scales=ks, value_scales=vs,
    )
    expected = _eager_attention(
        q, dequantize_kv(kq, ks), dequantize_kv(vq, vs),
        rel, table, sink, qpos, kpos, sliding,
    )
    torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)


@requires_cuda
@pytest.mark.parametrize("sliding", [True, False])
def test_prefill_attention_q8_matches_eager_on_dequantized(sliding):
    num_tokens, seq_len = 64, 256
    q = _rand((num_tokens, 24, 128), seed=11)
    keys = _rand((8, seq_len, 128), seed=12)
    values = _rand((8, seq_len, 128), seed=13)
    rel = _rand((num_tokens, 24, 16), seed=14, scale=0.1)
    table = _rand((1024, 16), seed=15, scale=0.1)
    sink = _rand((num_tokens, 24), seed=16)
    qpos = torch.arange(seq_len - num_tokens, seq_len, device="cuda")
    kpos = torch.arange(seq_len, device="cuda")

    kq, vq, ks, vs = _quantized_kv(keys, values)
    output = prefill_attention(
        q, kq, vq, rel, table, sink, qpos, kpos,
        sliding=sliding, key_scales=ks, value_scales=vs,
    )
    expected = _eager_attention(
        q, dequantize_kv(kq, ks), dequantize_kv(vq, vs),
        rel, table, sink, qpos, kpos, sliding,
    )
    torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)


@requires_cuda
def test_quantize_kv_batched_regions_match_separate_calls():
    """kv_offsets: each token writes its own region, exactly as if alone."""
    torch.manual_seed(0)
    heads, dim, length = 4, 128, 64
    x = torch.randn(heads, 2, dim, device="cuda")
    positions = torch.tensor([20, 5], device="cuda")
    offsets = torch.tensor([0, 32], dtype=torch.int64, device="cuda")

    quants_b = torch.zeros(heads, length, dim, dtype=torch.int8, device="cuda")
    scales_b = torch.zeros(
        heads, length, dim // 32, dtype=torch.float32, device="cuda"
    )
    quantize_kv(x, positions, quants_b, scales_b, kv_offsets=offsets)

    for tok, base in ((0, 0), (1, 32)):
        quants = torch.zeros_like(quants_b)
        scales = torch.zeros_like(scales_b)
        quantize_kv(
            x[:, tok:tok + 1], positions[tok:tok + 1], quants, scales
        )
        pos = int(positions[tok])
        torch.testing.assert_close(
            quants_b[:, base + pos], quants[:, pos], rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            scales_b[:, base + pos], scales[:, pos], rtol=0.0, atol=0.0
        )
