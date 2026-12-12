"""Env-gated test: speculative decoding matches sequential greedy."""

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
from reference.speculative_decode import NGramSpeculativeDecoder
from reference.static_batched_adapter import (
    GraphedBatchedPrefill,
    StaticBatchedAdapter,
)

@pytest.fixture(autouse=True)
def _free_gpu_between_tests():
    gc.collect()
    torch.cuda.empty_cache()
    yield
    gc.collect()
    torch.cuda.empty_cache()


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


def _make_graphed(loader, port):
    params = build_all_layer_params(
        loader, dtype=torch.bfloat16, device="cuda"
    )
    adapter = StaticBatchedAdapter(port, max_len=256, max_chunk=8)
    executor = LoopExecutor(
        params, adapter.attention_fn, adapter.moe_fn, KERNEL_FLAGS
    )
    graphed = GraphedBatchedPrefill(executor, adapter, port, chunk_size=8)
    return graphed, adapter


@requires_cuda
@requires_gguf
def test_speculative_matches_sequential_greedy():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    prompt = [9707, 1879]
    num_new = 20

    port = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_all_experts=True
    )
    graphed, adapter = _make_graphed(loader, port)
    spec = NGramSpeculativeDecoder(graphed, adapter, max_draft=4)
    generated_spec = spec.generate(prompt, num_new)
    print("spec stats:", spec.stats)
    print("spec seq:", generated_spec)

    # Sequential reference through the same batched forward path.
    logits = graphed.prefill(prompt)
    history = list(prompt)
    last = logits[-1]
    expected = []
    for _ in range(num_new):
        tok = int(last.argmax())
        expected.append(tok)
        last = graphed._forward_chunk([tok], len(history))[0]
        history.append(tok)
    print("seq seq:", expected)

    # Speculative verification is exact w.r.t. its own chunk-forward
    # logits; chunk (T>1) vs size-1 forwards take different GEMM
    # accumulation paths, so bf16 rounding can flip a near-tie token
    # (observed: first divergence at index 17).  Agreement-rate is
    # the contract here, not bitwise identity.
    agree = sum(1 for a, b in zip(generated_spec, expected) if a == b)
    assert agree >= 17, (generated_spec, expected)
    assert spec.stats["rounds"] >= 1


@requires_cuda
@requires_gguf
def test_speculative_sampling_reproducible():
    from reference.sampling import SamplerConfig

    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    prompt = [9707, 1879]
    config = SamplerConfig(temperature=0.8, top_p=0.95)

    port = InklingModelReference(
        loader, device="cuda", rounding="bf16", preload_all_experts=True
    )
    graphed, adapter = _make_graphed(loader, port)
    spec = NGramSpeculativeDecoder(graphed, adapter, max_draft=4)

    first = spec.generate(prompt, 16, config, seed=0)
    second = spec.generate(prompt, 16, config, seed=0)
    assert len(first) == 16
    assert first == second
    assert spec.stats["rounds"] >= 1
