"""Regression tests for real-model AttnRes source semantics.

Aligned to the actual Inkling 2 Mini model (llama.cpp `inkling2.cpp`
mix, splash `inkling2_reference.py`, gufo FORWARD.md), superseding the
earlier plan-prose interpretation:

* The partial state is the current residual stream.  At a block's first
  layer it equals the previous block's output (not yet stacked), so the
  attention sources are ``[v0, completed blocks ...]`` with **no** extra
  zero source.  Layer 6 reads 2 sources, layer 12 reads 3.
* Layer 0 has no attention mix at all (no `attn_res_query` in the
  checkpoint): its Q/K/V inputs are the normed embedding itself.
* After the attention output at a boundary layer, the partial (the
  attention output alone) joins the list for the MoE read.
* Full-attention layers (5, 11, 17, 23) carry three AttnRes queries --
  one current mix per Q/K/V stream -- already in pass 1.
"""

from __future__ import annotations

import pytest
import torch

from loop.contract import CONTRACT
from loop.loop_executor import (
    LayerParams,
    LoopFeatureFlags,
    build_attention_inputs,
    build_moe_inputs,
)
from loop.state_bank import FrozenPassMessages, LoopStateBank
from reference.attnres_read_reference import attnres_read_reference
from reference.cross_pass_read_reference import cross_pass_read_reference
from reference.message_gate_reference import message_gate_reference

D = CONTRACT.hidden_size
R = CONTRACT.gate_rank
T = 4


def _rand(shape, dtype, seed, scale=1.0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return (
        torch.randn(shape, generator=generator, dtype=torch.float32) * scale
    ).to(dtype)


def _params(dtype, seed, attn_query=None):
    gates = {}
    for idx, name in enumerate(("Q", "K", "V", "MOE")):
        gates[name] = (
            _rand((R, 2 * D), dtype, seed + 10 + idx, 1.0 / (2 * D) ** 0.5),
            _rand((D, R), dtype, seed + 20 + idx, 1.0 / R**0.5),
            _rand((D, R), dtype, seed + 30 + idx, 1.0 / R**0.5),
        )
    return LayerParams(
        attn_reader_query=(
            attn_query
            if attn_query is not None
            else _rand((D,), dtype, seed + 1)
        ),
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


def _previous_bank(dtype, seed=200):
    return FrozenPassMessages(
        _rand((T, D), dtype, seed),
        _rand((T, D), dtype, seed + 1),
    )


def test_layer0_builder_has_no_attention_mix():
    dtype = torch.float32
    v0 = _rand((T, D), dtype, seed=1)
    bank = LoopStateBank(v0)
    params = _params(dtype, seed=100)

    output = build_attention_inputs(
        bank, 0, 0, params, LoopFeatureFlags(), return_debug=True
    )

    # No mix: every stream input is the normed embedding itself.
    assert output.current_sources.shape == (T, 1, D)
    assert torch.equal(output.current_mix, v0)
    assert output.current_scores is None
    assert output.stream_current_mixes is None
    for stream_idx in range(3):
        assert torch.equal(output.mixed_qkv[:, stream_idx], v0)


def test_layer6_pass1_attention_sources_exclude_zero():
    dtype = torch.float32
    v0 = _rand((T, D), dtype, seed=2)
    b1 = _rand((T, D), dtype, seed=3)
    bank = LoopStateBank.start_core_pass(v0, b1, pass_idx=0)
    params = _params(dtype, seed=110)

    output = build_attention_inputs(
        bank, 6, 0, params, LoopFeatureFlags(), return_debug=True
    )

    assert output.current_sources.shape == (T, 2, D)
    assert torch.equal(output.current_sources[:, 0], v0)
    assert torch.equal(output.current_sources[:, 1], b1)

    _, _, _, expected_mix = attnres_read_reference(
        bank.visible_sources(6), params.attn_reader_query
    )
    torch.testing.assert_close(
        output.current_mix, expected_mix, rtol=1e-5, atol=1e-6
    )

    # Regression guard: adding a zero source (the old wrong semantics)
    # would dilute the softmax and change the mixture measurably.
    with_zero = torch.cat(
        (output.current_sources, torch.zeros_like(v0).unsqueeze(1)), dim=1
    )
    _, _, _, zero_mix = attnres_read_reference(
        with_zero, params.attn_reader_query
    )
    difference = (output.current_mix - zero_mix).abs().max().item()
    assert difference > 1e-2


def test_layer6_pass2_attention_sources_exclude_zero():
    dtype = torch.float32
    v0 = _rand((T, D), dtype, seed=4)
    b1 = _rand((T, D), dtype, seed=5)
    previous = _previous_bank(dtype)
    bank = LoopStateBank.start_core_pass(
        v0, b1, pass_idx=1, previous=previous
    )
    params = _params(dtype, seed=120)

    output = build_attention_inputs(
        bank, 6, 1, params, LoopFeatureFlags(), return_debug=True
    )

    assert output.current_sources.shape == (T, 2, D)
    assert torch.equal(output.current_sources[:, 1], b1)
    assert output.messages is not None
    assert output.messages.shape == (T, 4, D)

    _, _, _, expected_messages = cross_pass_read_reference(
        previous.b2, previous.b3, params.cross_pass_queries
    )
    torch.testing.assert_close(
        output.messages, expected_messages, rtol=1e-5, atol=1e-6
    )


def test_layer12_pass2_attention_sources_exclude_zero():
    dtype = torch.float32
    v0 = _rand((T, D), dtype, seed=6)
    b1 = _rand((T, D), dtype, seed=7)
    bank = LoopStateBank.start_core_pass(
        v0, b1, pass_idx=1, previous=_previous_bank(dtype)
    )
    params = _params(dtype, seed=130)

    for layer_idx in range(6, 12):
        bank.update_active_sum(
            _rand((T, D), dtype, seed=140 + layer_idx), layer_idx=layer_idx
        )
    bank.complete_b2()

    output = build_attention_inputs(
        bank, 12, 1, params, LoopFeatureFlags(), return_debug=True
    )

    assert output.current_sources.shape == (T, 3, D)
    assert torch.equal(
        output.current_sources[:, 2], bank.completed_blocks[1]
    )
    _, _, _, expected_mix = attnres_read_reference(
        bank.visible_sources(12), params.attn_reader_query
    )
    torch.testing.assert_close(
        output.current_mix, expected_mix, rtol=1e-5, atol=1e-6
    )


def test_layer6_pass2_moe_read_after_attention_update():
    dtype = torch.float32
    v0 = _rand((T, D), dtype, seed=8)
    b1 = _rand((T, D), dtype, seed=9)
    bank = LoopStateBank.start_core_pass(
        v0, b1, pass_idx=1, previous=_previous_bank(dtype)
    )
    params = _params(dtype, seed=150)

    attention_inputs = build_attention_inputs(
        bank, 6, 1, params, LoopFeatureFlags()
    )
    attention_output = _rand((T, D), dtype, seed=151)
    bank.update_active_sum(attention_output, layer_idx=6)

    moe = build_moe_inputs(
        bank, 6, 1, params, attention_inputs, LoopFeatureFlags()
    )

    # After the update the partial joins: [v0, B1, attention_output].
    assert moe.current_sources.shape == (T, 3, D)
    assert torch.equal(moe.current_sources[:, 2], attention_output)

    _, _, _, expected_mix = attnres_read_reference(
        bank.visible_sources(6), params.moe_reader_query
    )
    torch.testing.assert_close(
        moe.current_mix, expected_mix, rtol=1e-5, atol=1e-6
    )


def test_full_layer11_triple_queries_pass1():
    dtype = torch.float32
    v0 = _rand((T, D), dtype, seed=10)
    b1 = _rand((T, D), dtype, seed=11)
    bank = LoopStateBank.start_core_pass(v0, b1, pass_idx=0)
    triple_query = _rand((3, D), dtype, seed=160)
    params = _params(dtype, seed=170, attn_query=triple_query)

    for layer_idx in range(6, 11):
        bank.update_active_sum(
            _rand((T, D), dtype, seed=180 + layer_idx), layer_idx=layer_idx
        )

    output = build_attention_inputs(
        bank, 11, 0, params, LoopFeatureFlags(), return_debug=True
    )

    # Three per-stream mixes, each from its own query over [v0, B1, partial].
    assert output.stream_current_mixes is not None
    sources = bank.visible_sources(11)
    assert sources.shape == (T, 3, D)
    for stream_idx in range(3):
        _, _, _, expected = attnres_read_reference(
            sources, triple_query[stream_idx]
        )
        torch.testing.assert_close(
            output.stream_current_mixes[stream_idx],
            expected,
            rtol=1e-5,
            atol=1e-6,
        )
        # Pass-1 full layer: mixed streams are the per-stream mixes.
        torch.testing.assert_close(
            output.mixed_qkv[:, stream_idx],
            expected,
            rtol=1e-5,
            atol=1e-6,
        )
    assert output.messages is None
