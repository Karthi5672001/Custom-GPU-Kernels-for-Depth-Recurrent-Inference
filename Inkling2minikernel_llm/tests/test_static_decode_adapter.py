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
        assert int(logits.argmax()) == int(expected.argmax())
        # BF16 kernel rounding paths (attention exp-rounding, fused-gate
        # FP32 mixture vs materialized BF16 messages) diverge gradually;
        # greedy token agreement is the contract (maxdiff ~2 after steps).
        torch.testing.assert_close(
            logits, expected, rtol=0.25, atol=6.0
        )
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
        assert int(logits.argmax()) == int(expected.argmax())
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


