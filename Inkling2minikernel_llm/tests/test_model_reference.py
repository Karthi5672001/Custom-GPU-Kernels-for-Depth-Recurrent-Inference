"""Tests for the PyTorch model decode port (Milestone 17 groundwork).

Unit tests cover the port's primitives directly.  The real-checkpoint
decode smoke test is env-gated (INKLING_GGUF_PATH) because it needs the
26 GB file; oracle comparison against the splash NumPy reference is a
separate manual step (see docs/loop_development_status.md).
"""

from __future__ import annotations

import math
import os

import pytest
import torch

from loop.contract import CONTRACT
from reference.gguf_loader import GGUFLoader

D = CONTRACT.hidden_size
from reference.model_reference import (
    InklingModelReference,
    _block_mix,
    _l2_clip,
    _unweighted_norm,
)


def test_block_mix_matches_manual():
    torch.manual_seed(0)
    states = [torch.randn(8), torch.randn(8)]
    current = torch.randn(8)
    queries = torch.randn(3, 8)

    result = _block_mix(states, current, queries)

    stacked = torch.stack([*states, current])
    normed = stacked * torch.rsqrt(
        (stacked * stacked).mean(dim=-1, keepdim=True) + 1e-6
    )
    scores = normed @ queries.T / math.sqrt(8)
    weights = torch.softmax(scores, dim=0)
    expected = weights.T @ normed

    assert result.shape == (3, 8)
    torch.testing.assert_close(result, expected, rtol=1e-6, atol=1e-7)


def test_l2_clip_scales_only_long_vectors():
    short = torch.ones(4)
    long = torch.ones(8) * 10.0

    clipped_short = _l2_clip(short, 22.627)
    clipped_long = _l2_clip(long, 22.627)

    assert torch.equal(clipped_short, short)
    norm = torch.linalg.vector_norm(clipped_long)
    assert abs(norm.item() - 22.627) < 1e-4


def test_short_convolution_matches_manual():
    model = object.__new__(InklingModelReference)
    model._conv_hist = {}
    model._device = torch.device("cpu")
    model._rounding_mode = "fp32"
    model.record_trace = False
    model.trace = []

    taps = torch.tensor(
        [[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 0.0, 2.0]]
    )  # [channels=2, taps=4] oldest-first, tap3 = current
    rows = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]

    outputs = []
    for row in rows:
        outputs.append(model._short_conv(0, "k", row, taps))

    # Manual: zero history initially.
    window1 = [torch.zeros(2), torch.zeros(2), torch.zeros(2), rows[0]]
    manual1 = sum(
        taps[:, 3 - lag] * window1[3 - lag] for lag in range(4)
    )
    manual1 = (manual1 + rows[0]) / math.sqrt(5)
    window2 = [torch.zeros(2), torch.zeros(2), rows[0], rows[1]]
    manual2 = sum(
        taps[:, 3 - lag] * window2[3 - lag] for lag in range(4)
    )
    manual2 = (manual2 + rows[1]) / math.sqrt(5)

    torch.testing.assert_close(outputs[0], manual1)
    torch.testing.assert_close(outputs[1], manual2)


def test_short_convolution_batched_matches_sequential():
    model = object.__new__(InklingModelReference)
    model._conv_hist = {}
    model._device = torch.device("cpu")
    model._rounding_mode = "fp32"
    model.record_trace = False
    model.trace = []

    taps = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 0.0, 2.0]])
    rows = torch.tensor([[1.0, 2.0], [3.0, 4.0], [-1.0, 0.5]])

    batched = model._short_conv_batched(0, "k", rows, taps)

    seq_model = object.__new__(InklingModelReference)
    seq_model._conv_hist = {}
    seq_model._device = torch.device("cpu")
    seq_model._rounding_mode = "fp32"
    seq_model.record_trace = False
    seq_model.trace = []
    sequential = torch.stack(
        [seq_model._short_conv(0, "k", row, taps) for row in rows]
    )
    torch.testing.assert_close(batched, sequential, rtol=0.0, atol=0.0)


def test_unweighted_norm_zero_is_zero():
    result = _unweighted_norm(torch.zeros(5), 1e-6)
    assert torch.equal(result, torch.zeros(5))


def test_proj_fp32_weight_is_plain_matmul():
    model = object.__new__(InklingModelReference)
    torch.manual_seed(0)
    x = torch.randn(8)
    weight = torch.randn(4, 8)

    result = model._proj(x, weight)

    assert result.dtype == torch.float32
    torch.testing.assert_close(result, x @ weight.T, rtol=0.0, atol=0.0)


def test_proj_bf16_weight_uses_bf16_path():
    model = object.__new__(InklingModelReference)
    torch.manual_seed(0)
    x = torch.randn(8)
    weight = (torch.randn(4, 8) * 0.1).to(torch.bfloat16)

    result = model._proj(x, weight)

    expected = (x.to(torch.bfloat16) @ weight.T).float()
    assert result.dtype == torch.float32
    torch.testing.assert_close(result, expected, rtol=0.0, atol=0.0)
    # Close to the FP32 reference (bf16 rounding only).
    torch.testing.assert_close(
        result, x @ weight.float().T, rtol=2e-2, atol=2e-2
    )


def test_expert_cache_stats_initial():
    from collections import OrderedDict

    model = object.__new__(InklingModelReference)
    model._q8_cache_stats = {"hits": 3, "misses": 1}
    model._q8_block_cache = OrderedDict()
    model._q8_cache_current = 0
    model._q8_layer_cache = OrderedDict()

    stats = model.expert_cache_stats()

    assert stats["hits"] == 3
    assert stats["misses"] == 1
    assert stats["hit_rate"] == 0.75
    assert stats["block_entries"] == 0
    assert stats["layer_entries"] == 0


@pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q8_0 GGUF to run",
)
def test_real_checkpoint_prefill_matches_decode_loop():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    tokens = [9707, 1879, 11]

    decode_model = InklingModelReference(loader, device="cpu")
    decode_logits = decode_model.forward_tokens(tokens)

    prefill_model = InklingModelReference(loader, device="cpu")
    prefill_logits = prefill_model.prefill(tokens)

    assert prefill_logits.shape == decode_logits.shape
    torch.testing.assert_close(
        prefill_logits, decode_logits, rtol=1e-4, atol=1e-4
    )


@pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q8_0 GGUF to run",
)
def test_prefill_chunking_is_invariant():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    tokens = [9707, 1879, 11, 220, 45]

    whole = InklingModelReference(loader, device="cpu")
    whole_logits = whole.prefill(tokens, chunk_size=512)

    chunked = InklingModelReference(loader, device="cpu")
    chunked_logits = chunked.prefill(tokens, chunk_size=2)

    torch.testing.assert_close(
        chunked_logits, whole_logits, rtol=1e-4, atol=1e-4
    )
    assert chunked._position == whole._position == len(tokens)


@pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q8_0 GGUF to run",
)
def test_moe_batched_cuda_grouped_matches_cpu():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    torch.manual_seed(0)
    x_cpu = torch.randn(64, D)

    cpu_model = InklingModelReference(loader, device="cpu")
    expected = cpu_model._moe_batched(6, x_cpu)

    cuda_model = InklingModelReference(loader, device="cuda")
    actual = cuda_model._moe_batched(6, x_cpu.cuda())

    # Grouped kernel computes in BF16 (tl.dot inputs rounded); outputs
    # are O(10) sums, so absolute tolerance scales accordingly.
    torch.testing.assert_close(
        actual.cpu(), expected, rtol=2e-2, atol=5e-2
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)
@pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q8_0 GGUF to run",
)
def test_moe_cuda_grouped_matches_cpu_and_caches_blocks():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    torch.manual_seed(0)
    x_cpu = torch.randn(D)

    cpu_model = InklingModelReference(loader, device="cpu")
    expected = cpu_model._moe(6, x_cpu)

    cuda_model = InklingModelReference(loader, device="cuda")
    actual = cuda_model._moe(6, x_cpu.cuda())
    torch.testing.assert_close(
        actual.cpu(), expected, rtol=2e-2, atol=5e-2
    )

    # Second identical call must hit the Q8 block cache (no new loads).
    original = loader.q8_expert_blocks
    calls = []

    def counting(name, expert):
        calls.append((name, expert))
        return original(name, expert)

    loader.q8_expert_blocks = counting
    cuda_model._moe(6, x_cpu.cuda())
    assert calls == []


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)
@pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q8_0 GGUF to run",
)
def test_preload_core_experts_matches_decode():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])

    plain = InklingModelReference(loader, device="cuda", rounding="bf16")
    expected = plain.decode_token(9707)
    del plain
    torch.cuda.empty_cache()

    preloaded = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_core_experts=True
    )
    assert len(preloaded._q8_layer_cache) == 12
    actual = preloaded.decode_token(9707)

    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)
@pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q8_0 GGUF to run",
)
def test_preload_all_experts_matches_decode():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])

    plain = InklingModelReference(loader, device="cuda", rounding="bf16")
    expected = plain.decode_token(9707)
    del plain
    torch.cuda.empty_cache()

    preloaded = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_all_experts=True
    )
    assert len(preloaded._q8_layer_cache) == preloaded.layout.layers
    actual = preloaded.decode_token(9707)
    # No expert IO during decode: every lookup hits resident layers.
    stats = preloaded.expert_cache_stats()
    assert stats["misses"] == 0
    assert stats["hits"] > 0

    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q8_0 GGUF to run",
)
def test_real_checkpoint_decode_smoke():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    model = InklingModelReference(loader, device="cpu")

    tokens = [9707, 1879]
    logits_1 = model.decode_token(tokens[0])
    logits_2 = model.decode_token(tokens[1])

    assert logits_1.shape == (model.layout.vocabulary,)
    assert torch.isfinite(logits_1).all()
    assert torch.isfinite(logits_2).all()
    # Softcap bounds logits to [-30, 30].
    assert logits_1.abs().max().item() <= 30.0 + 1e-4

    # Deterministic: a fresh instance reproduces the same first logits.
    fresh = InklingModelReference(loader, device="cpu")
    # Loader tensor cache is shared via the loader; device copies are
    # per-instance but values identical.
    logits_1_repeat = fresh.decode_token(tokens[0])
    torch.testing.assert_close(
        logits_1_repeat, logits_1, rtol=1e-5, atol=1e-5
    )
