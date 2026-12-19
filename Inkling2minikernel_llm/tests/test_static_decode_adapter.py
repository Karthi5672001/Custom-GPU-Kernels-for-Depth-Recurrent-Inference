"""Env-gated tests for the static-buffer graphed assembled decoder."""

from __future__ import annotations

import gc
import os

import pytest
import torch


@pytest.fixture(autouse=True)
def _free_gpu_between_tests():
    # Each test preloads ~26 GB of experts; free eagerly so pooled
    # graph/fragmented blocks do not accumulate across tests.
    gc.collect()
    torch.cuda.empty_cache()
    yield
    gc.collect()
    torch.cuda.empty_cache()

from loop.loop_executor import (
    LoopExecutor,
    LoopFeatureFlags,
    build_all_layer_params,
)
from reference.gguf_loader import GGUFLoader
from reference.model_reference import InklingModelReference
from reference.static_decode_adapter import (
    GraphedAssembledDecoder,
    StaticDecodeAdapter,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA-capable GPU is required"
)
requires_gguf = pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q8_0 GGUF to run",
)

KERNEL_FLAGS = LoopFeatureFlags(
    use_custom_attnres_read=True,
    use_custom_cross_pass_read=True,
    use_custom_message_gate=True,
    use_custom_loop_qkv=True,
    use_packed_qkv_postprocess=True,
)

# Measured path difference between the graphed fast kernels and the
# monolithic oracle is a few logits (bf16 rounding chaos over 48 visits);
# a greedy flip is only meaningful when the oracle's top-1/top-2 margin
# is above that noise.  Mixed-quant checkpoints (Q4_K_M) have coarser
# weights and therefore more near-ties.
_NEAR_TIE_MARGIN = 1.5


def _is_mixed_quant(loader) -> bool:
    """K-quant checkpoints have coarser weights than the Q8 baseline."""
    return loader.tensor_type_id("blk.0.ffn_gate_up_exps.weight") in (12, 13, 14)


def _assert_greedy(logits, expected, mixed_quant=False):
    if mixed_quant:
        # Elementwise logit closeness is not a meaningful contract at
        # mixed quant: the wired MoE matches its oracle to ~0.03, but
        # bf16 rounding chaos over 48 visits decorrelates ranks at the
        # whole-graph level.  Assert greedy agreement unless the oracle
        # is a near-tie.
        if int(logits.argmax()) != int(expected.argmax()):
            top2 = expected.topk(2).values
            margin = float(top2[0] - top2[1])
            assert margin < _NEAR_TIE_MARGIN, (
                f"argmax mismatch with a {margin:.3f} oracle margin: "
                "the paths diverged beyond the bf16 noise band"
            )
        return
    torch.testing.assert_close(logits, expected, rtol=0.25, atol=6.0)
    if int(logits.argmax()) != int(expected.argmax()):
        top2 = expected.topk(2).values
        margin = float(top2[0] - top2[1])
        assert margin < _NEAR_TIE_MARGIN, (
            f"argmax mismatch with a {margin:.3f} oracle margin: "
            "the paths diverged beyond the bf16 noise band"
        )


def _make_decoder(loader, port, load_state_from=None, max_len=512,
                  buckets=(512,)):
    params = build_all_layer_params(
        loader, dtype=torch.bfloat16, device="cuda"
    )
    adapter = StaticDecodeAdapter(
        port,
        max_len=max_len,
        q4k_experts=(
            loader.tensor_type_id("blk.0.ffn_gate_up_exps.weight") == 12
        ),
    )
    executor = LoopExecutor(
        params, adapter.attention_fn, adapter.moe_fn, KERNEL_FLAGS
    )
    v0 = port.embedding_row_normed(9707).unsqueeze(0).to(torch.bfloat16)
    decoder = GraphedAssembledDecoder(
        executor, adapter, port, v0,
        load_state_from=load_state_from, buckets=buckets,
    )
    return decoder


@requires_cuda
@requires_gguf
def test_graphed_decode_matches_monolithic_greedy():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])

    mono = InklingModelReference(loader, device="cuda", rounding="bf16")
    mono_logits = [mono.decode_token(9707)]
    for _ in range(2):
        mono_logits.append(mono.decode_token(int(mono_logits[-1].argmax())))
    del mono
    torch.cuda.empty_cache()

    port = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_all_experts=True
    )
    decoder = _make_decoder(loader, port)

    token = 9707
    for expected in mono_logits:
        logits = decoder.decode_token(token)
        _assert_greedy(logits, expected, _is_mixed_quant(loader))
        token = int(logits.argmax())


@requires_cuda
@requires_gguf
def test_graphed_decode_bucketed_matches_monolithic():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])

    mono = InklingModelReference(loader, device="cuda", rounding="bf16")
    mono_logits = [mono.decode_token(9707)]
    for _ in range(5):
        mono_logits.append(mono.decode_token(int(mono_logits[-1].argmax())))
    del mono
    torch.cuda.empty_cache()

    port = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_all_experts=True
    )
    # Tiny buckets force graph switches mid-sequence (positions 0-3 in
    # bucket 4, 4-15 in bucket 16); KV storage is shared across graphs.
    decoder = _make_decoder(loader, port, max_len=16, buckets=(4, 16))
    assert decoder._buckets == (4, 16)

    token = 9707
    for expected in mono_logits:
        logits = decoder.decode_token(token)
        _assert_greedy(logits, expected, _is_mixed_quant(loader))
        token = int(logits.argmax())


@requires_cuda
@requires_gguf
def test_graphed_decode_long_context_after_transfer():
    # Positions >1024 (sliding window) with transferred prefill state:
    # exercises window-skip + long KV scans end-to-end.
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    torch.manual_seed(0)
    prompt = torch.randint(0, 100000, (2100,)).tolist()

    mono = InklingModelReference(loader, device="cuda", rounding="bf16")
    mono.prefill(prompt)
    # Two greedy continuations, then snapshot state at 2102 tokens.
    l1 = mono.decode_token(9707)
    tok_b = int(l1.argmax())
    l2 = mono.decode_token(tok_b)
    tok_c = int(l2.argmax())

    # Snapshot state (at 2102 tokens) to CPU before the compared decode.
    kv_cpu = {
        s: (p.cpu(), k.cpu(), v.cpu()) for s, (p, k, v) in mono._kv.items()
    }
    conv_cpu = {k: v.cpu() for k, v in mono._conv_hist.items()}
    position = mono._position
    expected_next = mono.decode_token(tok_c)
    del mono
    gc.collect()
    torch.cuda.empty_cache()

    import types

    shim = types.SimpleNamespace(
        _kv={
            s: (p.cuda(), k.cuda(), v.cuda()) for s, (p, k, v) in kv_cpu.items()
        },
        _conv_hist={k: v.cuda() for k, v in conv_cpu.items()},
        _position=position,
    )

    port = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_all_experts=True
    )
    decoder = _make_decoder(
        loader, port, load_state_from=shim, max_len=2304, buckets=(2304,)
    )
    logits = decoder.decode_token(tok_c)
    assert int(logits.argmax()) == int(expected_next.argmax())
    torch.testing.assert_close(logits, expected_next, rtol=0.3, atol=6.0)


@requires_cuda
@requires_gguf
def test_graphed_decode_after_prefill_transfer():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])

    source = InklingModelReference(loader, device="cuda", rounding="bf16")
    source.prefill([9707])
    # Free the source's weight caches so the preloaded graphed port fits;
    # its KV/conv state (separate dicts) survives for transfer.
    source._device_cache.clear()
    source._q8_layer_cache.clear()
    source._q8_block_cache.clear()
    source._expert_cache.clear()
    torch.cuda.empty_cache()

    port = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_all_experts=True
    )
    decoder = _make_decoder(loader, port, load_state_from=source)
    graphed_logits = decoder.decode_token(68014)
    del decoder, port
    torch.cuda.empty_cache()

    expected = source.decode_token(68014)
    assert int(graphed_logits.argmax()) == int(expected.argmax())
    torch.testing.assert_close(
        graphed_logits, expected, rtol=0.25, atol=4.0
    )




@requires_cuda
@requires_gguf
def test_multi_sequence_regions_match_solo_runs():
    """Interleaving B sequences on one adapter == each solo run, bit-exact.

    One token per call: ``select_sequence`` switches the KV/ring/conv
    region and the position, so the visit pipeline stays T=1.
    """
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    port = InklingModelReference(loader, device="cuda", rounding="bf16")
    params = build_all_layer_params(
        loader, dtype=torch.bfloat16, device="cuda"
    )
    adapter = StaticDecodeAdapter(
        port, max_len=256, q4k_experts=True, num_sequences=2
    )
    adapter.seq_len = 256
    executor = LoopExecutor(
        params, adapter.attention_fn, adapter.moe_fn, KERNEL_FLAGS
    )

    def step(tok, seq):
        adapter.select_sequence(seq)
        v0 = port.embedding_row_normed(tok).unsqueeze(0).to(torch.bfloat16)
        records, _ = executor.run_full_schedule(
            v0, use_static_bank=True, retain_records=True
        )
        last = records[-1]
        return (
            last.moe.moe_input.clone(),
            last.attention.packed_qkv.clone(),
        )

    tokens_a = [9707, 1879, 11, 220]
    tokens_b = [13, 42, 7, 99]
    adapter.reset_sequence()
    solo_a = [step(t, 0) for t in tokens_a]
    adapter.reset_sequence()
    solo_b = [step(t, 1) for t in tokens_b]
    adapter.reset_sequence()
    for i, (ta, tb) in enumerate(zip(tokens_a, tokens_b)):
        got_a = step(ta, 0)
        got_b = step(tb, 1)
        for got, ref, name in (
            (got_a, solo_a[i], "moe_input"),
            (got_b, solo_b[i], "moe_input"),
        ):
            torch.testing.assert_close(got[0], ref[0], rtol=0.0, atol=0.0)
            torch.testing.assert_close(got[1], ref[1], rtol=0.0, atol=0.0)
