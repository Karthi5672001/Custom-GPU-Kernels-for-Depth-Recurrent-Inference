"""Executor <-> model-port wiring test (env-gated, real checkpoint).

Runs one token through (a) the monolithic FP32 port and (b) the loop
executor with the port adapter as its attention/MoE callables, and
compares per-application traces and final logits.  Requires
INKLING_GGUF_PATH pointing at the real Q8_0 GGUF.
"""

from __future__ import annotations

import os

import pytest
import torch

from loop.contract import CONTRACT
from loop.loop_executor import (
    LayerParams,
    LoopExecutor,
    LoopFeatureFlags,
    build_all_layer_params,
)
from reference.gguf_loader import (
    GGUFLoader,
    load_core_msg_queries,
    load_gate_weights,
)
from reference.model_reference import (
    ExecutorPortAdapter,
    InklingModelReference,
    _block_mix,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q8_0 GGUF to run",
)

D = CONTRACT.hidden_size


def _bf16(tensor):
    return tensor.to(torch.bfloat16).contiguous()


def _layer_params(loader, layer, msg_queries):
    def w(name):
        return loader.tensor(f"blk.{layer}.{name}.weight")

    has_inp_norms = loader.has(f"blk.{layer}.attn_q_inp_norm.weight")
    if has_inp_norms:
        stream_norms = tuple(
            w(f"attn_{kind}_inp_norm").float()
            for kind in ("q", "k", "v")
        )
        shared_norm = stream_norms[0]
    else:
        shared_norm = w("attn_norm").float()
        stream_norms = (shared_norm, shared_norm, shared_norm)

    attn_query_name = f"blk.{layer}.attn_res_query.weight"
    attn_query = (
        loader.tensor(attn_query_name).float()
        if loader.has(attn_query_name)
        else torch.zeros(D)
    )

    gates = None
    cross_queries = None
    if CONTRACT.core_start <= layer < CONTRACT.core_end:
        gates = {
            name: tuple(t.float() for t in triple)
            for name, triple in load_gate_weights(loader, layer).items()
        }
        local = layer - CONTRACT.core_start
        cross_queries = msg_queries[local].float()

    return LayerParams(
        attn_reader_query=attn_query,
        moe_reader_query=w("ffn_res_query").float(),
        shared_norm_weight=shared_norm.float(),
        qkv_weights=tuple(
            w(f"attn_{kind}").T.contiguous().float()
            for kind in ("q", "k", "v")
        ),
        stream_norm_weights=stream_norms,
        post_attention_norm_weight=w("ffn_norm").float(),
        v_rms_weight=None,
        qk_clip_threshold=float(
            loader.metadata["inkling2_loop.attention.qk_clip"]
        ),
        epsilon=float(
            loader.metadata["inkling2_loop.attention.layer_norm_rms_epsilon"]
        ),
        cross_pass_queries=cross_queries,
        gate_weights=gates,
    )


def test_executor_adapter_matches_monolithic_port():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    token_id = 9707

    # Monolithic port.
    mono = InklingModelReference(loader, device="cpu", rounding="fp32")
    mono.record_trace = True
    mono_logits = mono.decode_token(token_id)

    # Executor + adapter, same loader/weights, FP32 reference dispatch.
    exec_model = InklingModelReference(loader, device="cpu", rounding="fp32")
    exec_model.record_trace = True
    adapter = ExecutorPortAdapter(exec_model)
    msg_queries = load_core_msg_queries(loader)
    params_by_layer = {
        layer: _layer_params(loader, layer, msg_queries)
        for layer in range(24)
    }
    executor = LoopExecutor(
        params_by_layer,
        adapter.attention_fn,
        adapter.moe_fn,
        LoopFeatureFlags(),
    )
    v0 = mono.embedding_row_normed(token_id).unsqueeze(0)
    records, bank = executor.run_full_schedule(v0)

    assert len(records) == 48

    # Per-application traces in execution order must agree.  (Mono slots
    # are execution indices; adapter slots are cache indices -- the
    # sequences differ as labels but align position-wise.)
    assert len(exec_model.trace) == len(mono.trace) == 48
    for position, ((_, attn_a, ffn_a), (_, attn_b, ffn_b)) in enumerate(
        zip(mono.trace, exec_model.trace)
    ):
        assert mono.trace[position][0] == position
        torch.testing.assert_close(attn_a, attn_b, rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(ffn_a, ffn_b, rtol=1e-3, atol=1e-4)

    # Final logits via the executor's bank state.
    final_hidden = records[-1].moe.current_sources[0, -1] + exec_model.trace[-1][2]
    stack = [bank.v0[0], *[b[0] for b in bank.completed_blocks[:3]]]
    final_mix = _block_mix(
        stack,
        final_hidden,
        exec_model._weight("output_res_query.weight").reshape(1, -1),
        exec_model.layout.norm_eps,
    )[0]
    exec_logits = exec_model._logits_from_final(final_mix)
    torch.testing.assert_close(
        exec_logits, mono_logits, rtol=1e-3, atol=1e-3
    )


def test_real_params_full_schedule_kernel_mode():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    params_by_layer = build_all_layer_params(
        loader, dtype=torch.bfloat16, device="cuda"
    )
    assert len(params_by_layer) == 24
    # Spot-check real shapes for a core layer.
    layer6 = params_by_layer[6]
    assert layer6.qkv_weights[0].shape == (2304, 3072)
    assert layer6.cross_pass_queries.shape == (4, 2304)

    def stub_attention(visit, inputs):
        return torch.full_like(
            inputs.current_mix, float(visit.layer_idx + 1)
        )

    def stub_moe(visit, inputs):
        return torch.full_like(
            inputs.moe_input, -0.5 * float(visit.layer_idx + 1)
        )

    executor = LoopExecutor(
        params_by_layer,
        stub_attention,
        stub_moe,
        LoopFeatureFlags(
            use_custom_attnres_read=True,
            use_custom_cross_pass_read=True,
            use_custom_message_gate=True,
            use_custom_loop_qkv=True,
            use_packed_qkv_postprocess=True,
        ),
    )
    v0 = torch.randn((1, D), device="cuda", dtype=torch.bfloat16)
    records, bank = executor.run_full_schedule(v0)

    assert len(records) == 48
    for record in records:
        assert torch.isfinite(record.attention.packed_qkv).all()
        assert torch.isfinite(record.moe.moe_input).all()
    torch.testing.assert_close(
        bank.completed_blocks[3],
        torch.full_like(bank.completed_blocks[3], 64.5),
        rtol=2e-2,
        atol=2e-2,
    )


def test_executor_adapter_batched_matches_prefill():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    tokens = [9707, 1879, 11]

    prefill_model = InklingModelReference(loader, device="cpu")
    prefill_model.record_trace = True
    prefill_logits = prefill_model.prefill(tokens)

    exec_model = InklingModelReference(loader, device="cpu")
    exec_model.record_trace = True
    adapter = ExecutorPortAdapter(exec_model)
    msg_queries = load_core_msg_queries(loader)
    params_by_layer = {
        layer: _layer_params(loader, layer, msg_queries)
        for layer in range(24)
    }
    executor = LoopExecutor(
        params_by_layer,
        adapter.attention_fn,
        adapter.moe_fn,
        LoopFeatureFlags(),
    )
    v0 = torch.stack(
        [exec_model.embedding_row_normed(t) for t in tokens], dim=0
    )
    records, bank = executor.run_full_schedule(v0)

    assert len(records) == 48
    assert len(exec_model.trace) == len(prefill_model.trace) == 48
    for (_, attn_a, ffn_a), (_, attn_b, ffn_b) in zip(
        prefill_model.trace, exec_model.trace
    ):
        torch.testing.assert_close(attn_a, attn_b, rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(ffn_a, ffn_b, rtol=1e-3, atol=1e-4)

    final_hidden = (
        records[-1].moe.current_sources[:, -1]
        + exec_model.trace[-1][2]
    )
    stack = [bank.v0, *bank.completed_blocks[:3]]
    final_mix = exec_model._block_mix_batched(
        stack,
        final_hidden,
        exec_model._weight("output_res_query.weight").reshape(1, -1),
        exec_model.layout.norm_eps,
    )[:, 0]
    exec_logits = exec_model._logits_from_final_batched(final_mix)
    torch.testing.assert_close(
        exec_logits, prefill_logits, rtol=1e-3, atol=1e-3
    )
