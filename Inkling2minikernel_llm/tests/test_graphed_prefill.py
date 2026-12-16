"""Env-gated tests for graphed batched prefill (static batched adapter)."""

from __future__ import annotations

import gc
import os

import pytest
import torch

from loop.loop_executor import (
    LoopExecutor,
    LoopFeatureFlags,
    build_all_layer_params,
)
from reference.gguf_loader import GGUFLoader
from reference.model_reference import InklingModelReference
from reference.static_batched_adapter import (
    GraphedBatchedPrefill,
    StaticBatchedAdapter,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA-capable GPU is required"
)
requires_gguf = pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q8_0 GGUF to run",
)

@pytest.fixture(autouse=True)
def _free_gpu_between_tests():
    gc.collect()
    torch.cuda.empty_cache()
    yield
    gc.collect()
    torch.cuda.empty_cache()


KERNEL_FLAGS = LoopFeatureFlags(
    use_custom_attnres_read=True,
    use_custom_cross_pass_read=True,
    use_custom_message_gate=True,
    use_custom_loop_qkv=True,
    use_packed_qkv_postprocess=True,
)


@requires_cuda
@requires_gguf
def test_graphed_prefill_matches_port_prefill():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    tokens = [9707, 1879, 11, 220]

    mono = InklingModelReference(loader, device="cuda", rounding="bf16")
    expected = mono.prefill(tokens)
    del mono
    gc.collect()
    torch.cuda.empty_cache()

    port = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_all_experts=True
    )
    params = build_all_layer_params(
        loader, dtype=torch.bfloat16, device="cuda"
    )
    adapter = StaticBatchedAdapter(
        port, max_len=64, max_chunk=2, layer_params=params
    )
    executor = LoopExecutor(
        params, adapter.attention_fn, adapter.moe_fn, KERNEL_FLAGS
    )
    # chunk_size=2 exercises one batched graph (T=2) only.
    graphed = GraphedBatchedPrefill(executor, adapter, port, chunk_size=2)
    logits = graphed.prefill(tokens)

    assert logits.shape == expected.shape
    # Per-row greedy agreement is the contract; bf16 rounding paths
    # (kernel attention, capturable GEMM) diverge at logit level.
    assert (logits.argmax(dim=-1) == expected.argmax(dim=-1)).all()
    torch.testing.assert_close(logits, expected, rtol=0.3, atol=6.0)


@requires_cuda
@requires_gguf
def test_graphed_prefill_then_decode_matches_monolithic():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    tokens = [9707, 1879]

    mono = InklingModelReference(loader, device="cuda", rounding="bf16")
    mono.prefill(tokens)
    expected_next = mono.decode_token(68014)
    del mono
    gc.collect()
    torch.cuda.empty_cache()

    port = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_all_experts=True
    )
    params = build_all_layer_params(
        loader, dtype=torch.bfloat16, device="cuda"
    )
    adapter = StaticBatchedAdapter(
        port, max_len=64, max_chunk=2, layer_params=params
    )
    executor = LoopExecutor(
        params, adapter.attention_fn, adapter.moe_fn, KERNEL_FLAGS
    )
    graphed = GraphedBatchedPrefill(executor, adapter, port, chunk_size=2)
    graphed.prefill(tokens)

    # Continue eagerly with the single-token static path on the same
    # buffers (position counter is at len(tokens) after prefill).
    from reference.model_reference import _block_mix

    v0 = port.embedding_row_normed(68014).unsqueeze(0).to(torch.bfloat16)
    records, bank = executor.run_full_schedule(v0, use_static_bank=True)
    final_hidden = (
        records[-1].moe.current_sources[0, -1].float()
        + adapter.last_ffn_out
    )
    stack = [bank.v0[0], *[b[0] for b in bank.completed_blocks[:3]]]
    final_mix = _block_mix(
        stack,
        final_hidden,
        port._weight("output_res_query.weight").reshape(1, -1),
        port.layout.norm_eps,
    )[0]
    logits = port._logits_from_final(final_mix)
    assert int(logits.argmax()) == int(expected_next.argmax())
    torch.testing.assert_close(
        logits, expected_next, rtol=0.3, atol=6.0
    )


@requires_cuda
@requires_gguf
def test_graphed_prefill_repeated_fresh_sequences():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    tokens = [9707, 1879, 11, 220, 9707, 1879]

    port = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_all_experts=True
    )
    params = build_all_layer_params(
        loader, dtype=torch.bfloat16, device="cuda"
    )
    adapter = StaticBatchedAdapter(
        port, max_len=8, max_chunk=2, layer_params=params
    )
    executor = LoopExecutor(
        params,
        adapter.attention_fn,
        adapter.moe_fn,
        KERNEL_FLAGS,
    )
    graphed = GraphedBatchedPrefill(executor, adapter, port, chunk_size=2)

    # A single sequence longer than max_len is still rejected.
    with pytest.raises(ValueError, match="exceeds adapter max_len"):
        graphed.prefill(tokens * 2)

    first = graphed.prefill(tokens)
    # Stale position (6) + len (6) > max_len (8): prefill is a fresh
    # sequence (reset_sequence inside), so this must not raise and
    # must reproduce the first run.
    second = graphed.prefill(tokens)
    assert (second.argmax(dim=-1) == first.argmax(dim=-1)).all()
    torch.testing.assert_close(second, first, rtol=0.3, atol=6.0)


@requires_cuda
@requires_gguf
def test_graphed_prefill_last_only_matches_full_last_row():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    tokens = [9707, 1879, 11, 220, 9707, 1879]

    port = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_all_experts=True
    )
    params = build_all_layer_params(
        loader, dtype=torch.bfloat16, device="cuda"
    )
    adapter = StaticBatchedAdapter(
        port, max_len=64, max_chunk=2, layer_params=params
    )
    executor = LoopExecutor(
        params,
        adapter.attention_fn,
        adapter.moe_fn,
        KERNEL_FLAGS,
    )
    graphed = GraphedBatchedPrefill(executor, adapter, port, chunk_size=2)

    full = graphed.prefill(tokens)
    last = graphed.prefill(tokens, last_only=True)
    assert last.shape == (1, full.shape[1])
    assert int(last[0].argmax()) == int(full[-1].argmax())
    torch.testing.assert_close(last[0], full[-1], rtol=0.3, atol=6.0)


@requires_cuda
@requires_gguf
def test_graphed_prefill_suffix_resume_matches_cold():
    # Prefix-cache machinery at the adapter level: processing a
    # prefix, then the suffix over resident state with the same
    # chunking, must reproduce the cold prefill's last row exactly
    # (identical kernels/positions, deterministic).  A suffix chunk
    # without a graph stops cleanly (caller finishes via decode).
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    tokens = [9707, 1879, 11, 220, 68014, 9707, 1879, 13]

    port = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_all_experts=True
    )
    params = build_all_layer_params(
        loader, dtype=torch.bfloat16, device="cuda"
    )
    adapter = StaticBatchedAdapter(
        port, max_len=64, max_chunk=2, layer_params=params
    )
    executor = LoopExecutor(
        params, adapter.attention_fn, adapter.moe_fn, KERNEL_FLAGS,
    )
    graphed = GraphedBatchedPrefill(executor, adapter, port, chunk_size=2)

    cold_last = graphed.prefill(tokens, last_only=True)[-1]

    # Resident prefix (state at position 4), then suffix resume.
    # Compared against the cold last_only row: the suffix path uses
    # the same 1-row head, whereas a full prefill's 2-row head GEMM
    # differs by bf16 ulps (pre-existing last_only behavior).
    graphed.prefill(tokens[:4])
    row, reached = graphed.prefill_suffix_graphed(tokens, 4)
    assert reached == len(tokens)
    assert row is not None
    torch.testing.assert_close(row, cold_last, rtol=0.0, atol=0.0)

    # Empty suffix is a no-op.
    row, reached = graphed.prefill_suffix_graphed(tokens, len(tokens))
    assert row is None
    assert reached == len(tokens)


@requires_cuda
@requires_gguf
def test_graphed_prefill_q8_kv_matches_port_and_decode():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    tokens = [9707, 1879, 11, 220] * 16

    mono = InklingModelReference(loader, device="cuda", rounding="bf16")
    expected = mono.prefill(tokens)
    expected_next = mono.decode_token(68014)
    del mono
    gc.collect()
    torch.cuda.empty_cache()

    port = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_all_experts=True
    )
    params = build_all_layer_params(
        loader, dtype=torch.bfloat16, device="cuda"
    )
    # Compare Q8 against the bf16 graphed path (isolates KV quant
    # error; bf16 graphed-vs-mono logit diffs at this length already
    # exceed the short-sequence tolerances).  Argmax agreement with
    # the monolithic port is the correctness anchor for both.
    from reference.model_reference import _block_mix

    def _run(q8):
        adapter = StaticBatchedAdapter(
            port,
            max_len=128,
            max_chunk=2,
            layer_params=params,
            kv_q8_full=q8,
        )
        executor = LoopExecutor(
            params,
            adapter.attention_fn,
            adapter.moe_fn,
            KERNEL_FLAGS,
        )
        graphed = GraphedBatchedPrefill(
            executor, adapter, port, chunk_size=2
        )
        logits = graphed.prefill(tokens)
        # Continue with the single-token path (decode attention).
        v0 = port.embedding_row_normed(68014).unsqueeze(0).to(
            torch.bfloat16
        )
        records, bank = executor.run_full_schedule(
            v0, use_static_bank=True
        )
        final_hidden = (
            records[-1].moe.current_sources[0, -1].float()
            + adapter.last_ffn_out
        )
        stack = [bank.v0[0], *[b[0] for b in bank.completed_blocks[:3]]]
        final_mix = _block_mix(
            stack,
            final_hidden,
            port._weight("output_res_query.weight").reshape(1, -1),
            port.layout.norm_eps,
        )[0]
        next_logits = port._logits_from_final(final_mix)
        out = (logits.float().cpu(), next_logits.float().cpu())
        del graphed, executor, adapter
        gc.collect()
        torch.cuda.empty_cache()
        return out

    bf16_logits, bf16_next = _run(False)
    q8_logits, q8_next = _run(True)
    expected_argmax = expected.argmax(dim=-1).cpu()
    assert (q8_logits.argmax(dim=-1) == expected_argmax).all()
    assert (bf16_logits.argmax(dim=-1) == expected_argmax).all()
    torch.testing.assert_close(q8_logits, bf16_logits, rtol=0.3, atol=6.0)
    assert int(q8_next.argmax()) == int(expected_next.argmax())
    assert int(q8_next.argmax()) == int(bf16_next.argmax())
    torch.testing.assert_close(q8_next, bf16_next, rtol=0.3, atol=6.0)


