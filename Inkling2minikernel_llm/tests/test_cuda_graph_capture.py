"""Tests for CUDA Graph capture of one attention-input visit (M19)."""

from __future__ import annotations

import pytest
import torch

from loop.contract import CONTRACT
from loop.graph_capture import (
    AttentionInputGraph,
    FullScheduleGraph,
    attention_input_forward,
)
from loop.loop_executor import (
    LayerParams,
    LoopExecutor,
    LoopFeatureFlags,
)

D = CONTRACT.hidden_size
R = CONTRACT.gate_rank
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)


def _rand(shape, dtype, seed, scale=1.0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return (
        torch.randn(shape, generator=generator, dtype=torch.float32) * scale
    ).to(dtype).cuda()


def _params(dtype, seed):
    gates = {}
    for idx, name in enumerate(("Q", "K", "V", "MOE")):
        gates[name] = (
            _rand((R, 2 * D), dtype, seed + 10 + idx, 1.0 / (2 * D) ** 0.5),
            _rand((D, R), dtype, seed + 20 + idx, 1.0 / R**0.5),
            _rand((D, R), dtype, seed + 30 + idx, 1.0 / R**0.5),
        )
    return LayerParams(
        attn_reader_query=_rand((D,), dtype, seed + 1),
        moe_reader_query=_rand((D,), dtype, seed + 2),
        shared_norm_weight=_rand((D,), dtype, seed + 3, 0.1) + 1.0,
        qkv_weights=(
            _rand((D, CONTRACT.q_width), dtype, seed + 4, 1.0 / D**0.5),
            _rand((D, CONTRACT.k_width), dtype, seed + 5, 1.0 / D**0.5),
            _rand((D, CONTRACT.v_width), dtype, seed + 6, 1.0 / D**0.5),
        ),
        stream_norm_weights=tuple(
            _rand((D,), dtype, seed + 7 + s, 0.1) + 1.0 for s in range(3)
        ),
        post_attention_norm_weight=_rand((D,), dtype, seed + 11, 0.1) + 1.0,
        v_rms_weight=_rand((128,), dtype, seed + 12, 0.1) + 1.0,
        qk_clip_threshold=100.0,
        cross_pass_queries=_rand((4, D), dtype, seed + 13),
        gate_weights=gates,
    )


@requires_cuda
def test_graph_replay_matches_eager_forward():
    dtype = torch.bfloat16
    params = _params(dtype, seed=100)
    sources = _rand((1, 3, D), dtype, seed=101)
    prev_b2 = _rand((1, D), dtype, seed=102)
    prev_b3 = _rand((1, D), dtype, seed=103)

    graph = AttentionInputGraph(sources, prev_b2, prev_b3, params)
    eager = attention_input_forward(sources, prev_b2, prev_b3, params)
    replayed = graph.replay(sources, prev_b2, prev_b3)

    for key in ("current_mix", "messages", "mixed_qkv", "packed_qkv", "q", "k", "v"):
        torch.testing.assert_close(
            replayed[key], eager[key], rtol=2e-2, atol=2e-2
        )
        assert torch.isfinite(replayed[key]).all()


@requires_cuda
def test_graph_replay_with_fresh_inputs():
    dtype = torch.bfloat16
    params = _params(dtype, seed=200)
    sources = _rand((1, 3, D), dtype, seed=201)
    prev_b2 = _rand((1, D), dtype, seed=202)
    prev_b3 = _rand((1, D), dtype, seed=203)

    graph = AttentionInputGraph(sources, prev_b2, prev_b3, params)

    # Second replay with entirely fresh inputs must track eager exactly.
    sources2 = _rand((1, 3, D), dtype, seed=211)
    prev_b2_2 = _rand((1, D), dtype, seed=212)
    prev_b3_2 = _rand((1, D), dtype, seed=213)
    eager2 = attention_input_forward(sources2, prev_b2_2, prev_b3_2, params)
    replayed2 = graph.replay(sources2, prev_b2_2, prev_b3_2)

    for key in ("packed_qkv", "q", "k", "v"):
        torch.testing.assert_close(
            replayed2[key], eager2[key], rtol=2e-2, atol=2e-2
        )

    # Replaying the original inputs again restores the original outputs.
    replayed3 = graph.replay(sources, prev_b2, prev_b3)
    eager1 = attention_input_forward(sources, prev_b2, prev_b3, params)
    torch.testing.assert_close(
        replayed3["packed_qkv"], eager1["packed_qkv"], rtol=2e-2, atol=2e-2
    )


@requires_cuda
def test_full_schedule_graph_replay_matches_eager():
    dtype = torch.bfloat16
    params = _params(dtype, seed=400)
    params_by_layer = {layer: params for layer in range(24)}
    flags = LoopFeatureFlags(
        use_custom_attnres_read=True,
        use_custom_cross_pass_read=True,
        use_custom_message_gate=True,
        use_custom_loop_qkv=True,
        use_packed_qkv_postprocess=True,
    )

    def stub_attention(visit, inputs):
        return torch.full_like(
            inputs.current_mix, float(visit.layer_idx + 1)
        )

    def stub_moe(visit, inputs):
        return torch.full_like(
            inputs.moe_input, -0.5 * float(visit.layer_idx + 1)
        )

    executor = LoopExecutor(
        params_by_layer, stub_attention, stub_moe, flags
    )
    v0 = _rand((1, D), dtype, seed=401)

    eager_records, eager_bank = executor.run_full_schedule(
        v0, use_static_bank=True
    )
    eager_packed = [r.attention.packed_qkv.clone() for r in eager_records]
    eager_moe = [r.moe.moe_input.clone() for r in eager_records]

    graph = FullScheduleGraph(executor, v0)
    records, bank = graph.replay()

    assert len(records) == 48
    torch.testing.assert_close(
        bank.completed_blocks[3],
        torch.full_like(bank.completed_blocks[3], 64.5),
        rtol=2e-2,
        atol=2e-2,
    )
    for record, exp_packed, exp_moe in zip(
        records, eager_packed, eager_moe
    ):
        torch.testing.assert_close(
            record.attention.packed_qkv, exp_packed, rtol=2e-2, atol=2e-2
        )
        torch.testing.assert_close(
            record.moe.moe_input, exp_moe, rtol=2e-2, atol=2e-2
        )

    # Fresh-input replay must track a fresh eager run.
    v0_fresh = _rand((1, D), dtype, seed=402)
    fresh_records, _ = executor.run_full_schedule(
        v0_fresh, use_static_bank=True
    )
    fresh_packed = [
        r.attention.packed_qkv.clone() for r in fresh_records
    ]
    replayed_records, _ = graph.replay(v0_fresh)
    for record, exp_packed in zip(replayed_records, fresh_packed):
        torch.testing.assert_close(
            record.attention.packed_qkv, exp_packed, rtol=2e-2, atol=2e-2
        )

    torch.testing.assert_close(
        eager_bank.completed_blocks[3],
        torch.full_like(eager_bank.completed_blocks[3], 64.5),
        rtol=2e-2,
        atol=2e-2,
    )


@requires_cuda
def test_graph_replay_rejects_shape_change():
    dtype = torch.bfloat16
    params = _params(dtype, seed=300)
    sources = _rand((1, 3, D), dtype, seed=301)
    prev = _rand((1, D), dtype, seed=302)

    graph = AttentionInputGraph(sources, prev, prev, params)

    with pytest.raises(ValueError):
        graph.replay(_rand((2, 3, D), dtype, seed=303), prev, prev)
