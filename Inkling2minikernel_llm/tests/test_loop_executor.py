"""Tests for the loop executor schedule (Milestones 15-17 partial).

Attention and MoE computation are deterministic stubs (constant outputs
per layer), which makes every block sum hand-computable.  This validates
scheduling, cache indexing, pass resets, pass-1 bypass and frozen-bank
immutability.  It does **not** validate model-level logits: no checkpoint
or model harness exists in this repo (Milestone 17 gate, see
docs/loop_development_status.md).  The GPU test compares kernel-mode vs
reference-mode executor records across all 48 visits -- the strongest
model-free agreement check available.
"""

from __future__ import annotations

import pytest
import torch

from loop.contract import (
    CONTRACT,
    NUM_PHYSICAL_LAYERS,
    cache_index,
)
from loop.loop_executor import (
    LayerParams,
    LoopExecutor,
    LoopFeatureFlags,
)
from loop.visit_index import execution_visit_indices

D = CONTRACT.hidden_size
R = CONTRACT.gate_rank


def _rand(shape, dtype, seed, scale=1.0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return (
        torch.randn(shape, generator=generator, dtype=torch.float32) * scale
    ).to(dtype)


def _make_params(dtype, seed, core=False):
    gates = None
    if core:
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
        cross_pass_queries=(
            _rand((4, D), dtype, seed + 13) if core else None
        ),
        gate_weights=gates,
    )


def _params_by_layer(dtype):
    core = _make_params(dtype, seed=100, core=True)
    non_core = _make_params(dtype, seed=200, core=False)
    return {
        layer: (core if 6 <= layer < 18 else non_core)
        for layer in range(NUM_PHYSICAL_LAYERS)
    }


def _stub_attention(visit, inputs):
    value = float(visit.layer_idx + 1)
    return torch.full_like(inputs.current_mix, value)


def _stub_moe(visit, inputs):
    value = -0.5 * float(visit.layer_idx + 1)
    return torch.full_like(inputs.moe_input, value)


def _run(dtype=torch.float32, num_tokens=2, flags=None, device="cpu"):
    params = _params_by_layer(dtype)
    if device == "cuda":
        params = {
            layer: _move_params(p, device)
            for layer, p in params.items()
        }
    executor = LoopExecutor(
        params,
        _stub_attention,
        _stub_moe,
        flags or LoopFeatureFlags(),
    )
    v0 = _rand((num_tokens, D), dtype, seed=999).to(device)
    return executor.run_full_schedule(v0)


def _move_params(params, device):
    def move(tensor):
        return None if tensor is None else tensor.to(device)

    gates = None
    if params.gate_weights is not None:
        gates = {
            name: tuple(move(t) for t in triple)
            for name, triple in params.gate_weights.items()
        }
    return LayerParams(
        attn_reader_query=move(params.attn_reader_query),
        moe_reader_query=move(params.moe_reader_query),
        shared_norm_weight=move(params.shared_norm_weight),
        qkv_weights=tuple(move(t) for t in params.qkv_weights),
        stream_norm_weights=tuple(
            move(t) for t in params.stream_norm_weights
        ),
        post_attention_norm_weight=move(
            params.post_attention_norm_weight
        ),
        v_rms_weight=move(params.v_rms_weight),
        qk_clip_threshold=params.qk_clip_threshold,
        epsilon=params.epsilon,
        cross_pass_queries=move(params.cross_pass_queries),
        gate_weights=gates,
    )


def test_full_schedule_visit_order_and_cache_indices():
    records, _ = _run()

    assert len(records) == 48
    indices = [r.visit.visit_index for r in records]
    assert indices == list(execution_visit_indices())

    for record in records:
        visit = record.visit
        assert visit.cache_index == cache_index(
            visit.layer_idx, visit.pass_idx
        )
        assert record.attention.visit == visit
        assert record.moe.visit == visit

    layers = [r.visit.layer_idx for r in records]
    passes = [r.visit.pass_idx for r in records]
    assert layers == (
        list(range(0, 6)) + list(range(6, 18)) * 3 + list(range(18, 24))
    )
    assert passes == [0] * 18 + [1] * 12 + [2] * 12 + [0] * 6


def test_staged_expansion_positions():
    records, _ = _run()

    by_visit = {(r.visit.layer_idx, r.visit.pass_idx): r for r in records}

    # Expansion order: layer 6 pass 2 first appears after prelude+pass1,
    # then the rest of pass 2, pass 3, and finally the coda.
    order = [(r.visit.layer_idx, r.visit.pass_idx) for r in records]
    assert order.index((6, 1)) == 18
    assert order.index((17, 1)) == 29
    assert order.index((6, 2)) == 30
    assert order.index((17, 2)) == 41
    assert order.index((18, 0)) == 42

    assert by_visit[(6, 1)].visit.cache_index == 24
    assert by_visit[(17, 2)].visit.cache_index == 47
    assert by_visit[(18, 0)].visit.cache_index == 18


def test_pass1_bypass_and_pass_reset_sources():
    records, _ = _run()

    for record in records:
        visit = record.visit
        is_core_recurrent = visit.pass_idx > 0
        if is_core_recurrent:
            assert record.attention.messages is not None
        else:
            assert record.attention.messages is None

    # Layer 6, pass 2 entrance: sources are [v0, B1] (current residual
    # is B1 itself, not yet stacked; no zero source).
    pass2_first = next(
        r for r in records if (r.visit.layer_idx, r.visit.pass_idx) == (6, 1)
    )
    sources = pass2_first.attention.current_sources
    assert sources.shape == (2, 2, D)


def test_block_sums_and_frozen_bank_values():
    records, bank = _run()

    # Per layer the stubs add (l+1) - (l+1)/2 = (l+1)/2 to the block sum.
    expected_b2_pass2 = sum((l + 1) / 2 for l in range(6, 12))  # 28.5
    expected_b3_pass2 = sum((l + 1) / 2 for l in range(12, 18))  # 46.5
    expected_b4 = sum((l + 1) / 2 for l in range(18, 24))  # 64.5

    # The returned bank's frozen previous bank is pass 2's completed
    # B2/B3 (frozen when pass 3 started) and must be untouched by pass 3
    # and the coda.
    previous = bank.previous_messages
    assert previous is not None
    torch.testing.assert_close(
        previous.b2,
        torch.full_like(previous.b2, expected_b2_pass2),
        rtol=0.0,
        atol=1e-5,
    )
    torch.testing.assert_close(
        previous.b3,
        torch.full_like(previous.b3, expected_b3_pass2),
        rtol=0.0,
        atol=1e-5,
    )

    # Final completed blocks: B1 (prelude), then pass-3 B2/B3 sums (28.5,
    # 46.5 by the same stub arithmetic), then coda B4.
    completed = bank.completed_blocks
    assert len(completed) == 4
    torch.testing.assert_close(
        completed[1],
        torch.full_like(completed[1], expected_b2_pass2),
        rtol=0.0,
        atol=1e-5,
    )
    torch.testing.assert_close(
        completed[2],
        torch.full_like(completed[2], expected_b3_pass2),
        rtol=0.0,
        atol=1e-5,
    )
    torch.testing.assert_close(
        completed[3],
        torch.full_like(completed[3], expected_b4),
        rtol=0.0,
        atol=1e-5,
    )
    assert torch.equal(bank.active_sum, torch.zeros_like(bank.active_sum))


def test_static_bank_schedule_matches_and_streaming_mode():
    dtype = torch.float32
    params = _params_by_layer(dtype)

    # Static-bank eager schedule: same stub block sums as the clone bank.
    static_executor = LoopExecutor(
        params, _stub_attention, _stub_moe, LoopFeatureFlags()
    )
    v0 = _rand((2, D), dtype, seed=999)
    static_records, static_bank = static_executor.run_full_schedule(
        v0, use_static_bank=True
    )
    assert len(static_records) == 48
    torch.testing.assert_close(
        static_bank.completed_blocks[3],
        torch.full_like(static_bank.completed_blocks[3], 64.5),
        rtol=0.0,
        atol=1e-5,
    )

    # Streaming mode: no retained records, callback sees all 48 visits.
    streamed_packed = []

    def on_visit(record):
        streamed_packed.append(record.attention.packed_qkv.clone())

    streaming_executor = LoopExecutor(
        params,
        _stub_attention,
        _stub_moe,
        LoopFeatureFlags(),
        on_visit=on_visit,
    )
    records, _ = streaming_executor.run_full_schedule(
        v0, retain_records=False
    )
    assert records == []
    assert len(streamed_packed) == 48
    assert torch.equal(
        streamed_packed[-1], static_records[-1].attention.packed_qkv
    )


def test_all_records_finite():
    records, bank = _run()
    for record in records:
        for tensor in (
            record.attention.current_mix,
            record.attention.packed_qkv,
            record.attention.q,
            record.attention.k,
            record.attention.v,
            record.moe.moe_input,
        ):
            assert torch.isfinite(tensor).all()
    for tensor in bank.completed_blocks:
        assert torch.isfinite(tensor).all()


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)
def test_kernel_mode_matches_reference_mode_all_48_visits():
    # Milestone 17 (partial, model-free): kernel-mode and reference-mode
    # executor records agree on packed QKV and MoE inputs at every visit.
    # This is the strongest agreement check possible without checkpoint
    # weights / the attention+MoE model code; final-logit agreement
    # remains blocked on those (see docs/loop_development_status.md).
    dtype = torch.bfloat16
    reference_records, _ = _run(dtype=dtype, num_tokens=1, device="cuda")
    kernel_flags = LoopFeatureFlags(
        use_custom_attnres_read=True,
        use_custom_cross_pass_read=True,
        use_custom_message_gate=True,
        use_custom_loop_qkv=True,
        use_packed_qkv_postprocess=True,
    )
    kernel_records, _ = _run(
        dtype=dtype,
        num_tokens=1,
        flags=kernel_flags,
        device="cuda",
    )

    assert len(kernel_records) == len(reference_records) == 48
    for ref_record, kern_record in zip(reference_records, kernel_records):
        assert kern_record.visit == ref_record.visit
        # Kernel mode at T=1 uses the fused QKV+postprocess path, whose
        # packed_qkv holds post-processed values; compare processed
        # Q/K/V directly and packed only self-consistently.
        torch.testing.assert_close(
            kern_record.moe.moe_input,
            ref_record.moe.moe_input,
            rtol=2e-2,
            atol=2e-2,
        )
        for kern_tensor, ref_tensor in (
            (kern_record.attention.q, ref_record.attention.q),
            (kern_record.attention.k, ref_record.attention.k),
            (kern_record.attention.v, ref_record.attention.v),
        ):
            torch.testing.assert_close(
                kern_tensor, ref_tensor, rtol=2e-2, atol=2e-2
            )
        rebuilt_packed = torch.cat(
            [
                kern_record.attention.q.reshape(1, -1),
                kern_record.attention.k.reshape(1, -1),
                kern_record.attention.v.reshape(1, -1),
            ],
            dim=1,
        )
        torch.testing.assert_close(
            kern_record.attention.packed_qkv,
            rebuilt_packed,
            rtol=0.0,
            atol=0.0,
        )
