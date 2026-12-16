"""Tests for split-KV (Flash-Decoding style) decode attention."""

from __future__ import annotations

import pytest
import torch

from kernels.decode_attention import decode_attention
from kernels.kv_q8 import dequantize_kv, quantize_kv
from tests.test_decode_attention import _eager_attention, _rand

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)


def _case(num_tokens, seq_len, seed=1):
    q = _rand((num_tokens, 24, 128), seed=seed + num_tokens + seq_len)
    keys = _rand((8, seq_len, 128), seed=seed + 1)
    values = _rand((8, seq_len, 128), seed=seed + 2)
    rel = _rand((num_tokens, 24, 16), seed=seed + 3, scale=0.1)
    table = _rand((1024, 16), seed=seed + 4, scale=0.1)
    sink = _rand((num_tokens, 24), seed=seed + 5)
    qpos = torch.arange(seq_len - num_tokens, seq_len, device="cuda")
    kpos = torch.arange(seq_len, device="cuda")
    return q, keys, values, rel, table, sink, qpos, kpos


@requires_cuda
@pytest.mark.parametrize("sliding", [True, False])
@pytest.mark.parametrize("rounding", ["fp32", "bf16"])
@pytest.mark.parametrize("num_tokens,seq_len", [(1, 4096), (128, 1024)])
def test_split_matches_eager(sliding, rounding, num_tokens, seq_len):
    q, keys, values, rel, table, sink, qpos, kpos = _case(
        num_tokens, seq_len, seed=100
    )
    out = decode_attention(
        q, keys, values, rel, table, sink, qpos, kpos,
        sliding=sliding, rounding=rounding, kv_splits=4,
    )
    expected = _eager_attention(
        q, keys, values, rel, table, sink, qpos, kpos, sliding
    )
    torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)


@requires_cuda
def test_split_auto_at_large_seq_matches_legacy():
    args = _case(1, 20000, seed=200)
    q, keys, values, rel, table, sink, qpos, kpos = args
    auto = decode_attention(
        q, keys, values, rel, table, sink, qpos, kpos, sliding=False
    )
    legacy = decode_attention(
        q, keys, values, rel, table, sink, qpos, kpos,
        sliding=False, kv_splits=1,
    )
    # Auto must have taken the split path (seq > 16384) and agree with
    # the legacy kernel up to merge reassociation.
    torch.testing.assert_close(auto, legacy, rtol=2e-2, atol=2e-2)


@requires_cuda
def test_split_q8_matches_eager_on_dequantized():
    q, keys, values, rel, table, sink, qpos, kpos = _case(1, 2048, seed=300)
    seq = keys.shape[1]
    positions = torch.arange(seq, device="cuda")
    kq = torch.zeros_like(keys, dtype=torch.int8)
    vq = torch.zeros_like(values, dtype=torch.int8)
    ks = torch.zeros(8, seq, 4, device="cuda", dtype=torch.float32)
    vs = torch.zeros_like(ks)
    quantize_kv(keys, positions, kq, ks)
    quantize_kv(values, positions, vq, vs)
    out = decode_attention(
        q, kq, vq, rel, table, sink, qpos, kpos,
        sliding=False, rounding="bf16",
        key_scales=ks, value_scales=vs, kv_splits=4,
    )
    expected = _eager_attention(
        q, dequantize_kv(kq, ks), dequantize_kv(vq, vs),
        rel, table, sink, qpos, kpos, False,
    )
    torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)


@requires_cuda
def test_split_is_graph_capturable():
    args = _case(1, 4096, seed=400)
    q, keys, values, rel, table, sink, qpos, kpos = args

    def run():
        return decode_attention(
            q, keys, values, rel, table, sink, qpos, kpos,
            sliding=False, kv_splits=4,
        )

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

    keys.normal_(std=0.5)
    expected2 = run()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_out, expected2, rtol=0.0, atol=0.0)
