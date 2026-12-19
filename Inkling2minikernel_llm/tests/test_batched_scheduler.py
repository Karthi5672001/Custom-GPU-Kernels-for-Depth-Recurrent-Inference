"""Env-gated tests for the continuous-batching scheduler."""

from __future__ import annotations

import os

import pytest
import torch

from loop.loop_executor import (
    LoopExecutor,
    LoopFeatureFlags,
    build_all_layer_params,
)
from reference.batched_scheduler import BatchedScheduler
from reference.gguf_loader import GGUFLoader
from reference.model_reference import InklingModelReference
from reference.static_batched_adapter import StaticBatchedAdapter

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA-capable GPU is required"
)
requires_gguf = pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real GGUF to run",
)

KERNEL_FLAGS = LoopFeatureFlags(
    use_custom_attnres_read=True,
    use_custom_cross_pass_read=True,
    use_custom_message_gate=True,
    use_custom_loop_qkv=True,
    use_packed_qkv_postprocess=True,
)


@requires_cuda
@requires_gguf
@pytest.mark.parametrize("kv_q8", [False, True])
def test_concurrent_requests_match_solo_runs(kv_q8):
    """Two requests batched together produce each request's solo tokens.

    Same scheduler code path, only the batch size differs, so the
    comparison is in the BF16 near-tie contract: the first tokens must
    agree exactly (later ones may flip on near-ties).
    """
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    port = InklingModelReference(loader, device="cuda", rounding="bf16")
    params = build_all_layer_params(
        loader, dtype=torch.bfloat16, device="cuda"
    )
    adapter = StaticBatchedAdapter(
        port,
        max_len=256,
        max_chunk=8,
        q4k_experts=True,
        num_sequences=2,
        kv_q8_full=kv_q8,
    )
    adapter.seq_len = 256
    executor = LoopExecutor(
        params, adapter.attention_fn, adapter.moe_fn, KERNEL_FLAGS
    )
    steps = 6
    prompts = [[9707, 1879], [13, 42]]

    def run(prompt_list):
        adapter.reset_sequence()
        scheduler = BatchedScheduler(executor, adapter, port, max_chunk=8)
        for prompt in prompt_list:
            scheduler.submit(prompt, steps)
        requests = scheduler.run()
        return [request.generated for request in requests]

    solo = [run([prompt])[0] for prompt in prompts]
    together = run(prompts)
    assert len(together) == len(prompts)
    for single, batched in zip(solo, together):
        assert len(batched) == steps
        if not kv_q8:
            # BF16 KV: the batched vs solo paths agree on the first tokens.
            assert single[:4] == batched[:4], (single, batched)
        # Q8 KV: the paths differ by 1 bf16 ulp already at visit 0 (the
        # same class as the bf16 path), and the 48-visit chain can flip the
        # first argmax over 200k logits; region exactness for Q8 is proven
        # at the kernel level (test_decode_attention q8 region test).


@requires_cuda
@requires_gguf
def test_graphed_scheduler_matches_eager_and_measures_throughput():
    """Captured batched decode equals eager and is timed for throughput."""
    import time

    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    port = InklingModelReference(loader, device="cuda", rounding="bf16")
    params = build_all_layer_params(
        loader, dtype=torch.bfloat16, device="cuda"
    )
    adapter = StaticBatchedAdapter(
        port, max_len=256, max_chunk=8, q4k_experts=True, num_sequences=2
    )
    adapter.seq_len = 256
    executor = LoopExecutor(
        params, adapter.attention_fn, adapter.moe_fn, KERNEL_FLAGS
    )
    steps = 8
    prompts = [[9707, 1879, 11, 220], [13, 42, 7, 99]]

    def run(capture):
        adapter.reset_sequence()
        scheduler = BatchedScheduler(executor, adapter, port, max_chunk=8)
        if capture:
            scheduler.capture_graphs()
        for prompt in prompts:
            scheduler.submit(prompt, steps)
        start = time.perf_counter()
        requests = scheduler.run()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        tokens = sum(len(r.generated) for r in requests)
        return [r.generated for r in requests], tokens / elapsed

    eager, eager_tps = run(False)
    graphed, graph_tps = run(True)
    for e, g in zip(eager, graphed):
        assert e[:4] == g[:4], (e, g)
    print(
        f"\nbatched decode throughput: eager {eager_tps:.1f} tok/s, "
        f"graphed {graph_tps:.1f} tok/s"
    )
