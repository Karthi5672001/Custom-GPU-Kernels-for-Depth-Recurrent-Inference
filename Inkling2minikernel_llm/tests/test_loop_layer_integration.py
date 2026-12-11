"""Integration tests for one layer's attention and MoE inputs (M13/M14).

Target: physical layer 6, pass 2 (pass_idx=1), current-depth AttnRes ->
cross-pass read -> Q/K/V gates -> stream inverse-RMS -> loop QKV ->
packed post-processing, plus the post-attention MoE input path.  Every
intermediate is compared against the independent references.  The
attention *computation* itself is external to this project; tests feed a
known attention-output tensor into the bank, exactly as the model would.
"""

from __future__ import annotations

import pytest
import torch

from kernels.loop_qkv_projection import loop_qkv_projection_reference
from loop.contract import CONTRACT, CrossPassStream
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


def _rand(shape, dtype, seed, scale=1.0, device="cpu"):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return (
        torch.randn(shape, generator=generator, dtype=torch.float32) * scale
    ).to(dtype).to(device)


def _make_params(dtype, seed, device="cpu"):
    gates = {}
    for idx, name in enumerate(("Q", "K", "V", "MOE")):
        gates[name] = (
            _rand((R, 2 * D), dtype, seed + 10 + idx, 1.0 / (2 * D) ** 0.5, device),
            _rand((D, R), dtype, seed + 20 + idx, 1.0 / R**0.5, device),
            _rand((D, R), dtype, seed + 30 + idx, 1.0 / R**0.5, device),
        )
    return LayerParams(
        attn_reader_query=_rand((D,), dtype, seed + 1, device=device),
        moe_reader_query=_rand((D,), dtype, seed + 2, device=device),
        shared_norm_weight=_rand((D,), dtype, seed + 3, 0.1, device) + 1.0,
        qkv_weights=(
            _rand((D, CONTRACT.q_width), dtype, seed + 4, 1.0 / D**0.5, device),
            _rand((D, CONTRACT.k_width), dtype, seed + 5, 1.0 / D**0.5, device),
            _rand((D, CONTRACT.v_width), dtype, seed + 6, 1.0 / D**0.5, device),
        ),
        stream_norm_weights=tuple(
            _rand((D,), dtype, seed + 7 + s, 0.1, device) + 1.0
            for s in range(3)
        ),
        post_attention_norm_weight=(
            _rand((D,), dtype, seed + 11, 0.1, device) + 1.0
        ),
        v_rms_weight=_rand((128,), dtype, seed + 12, 0.1, device) + 1.0,
        qk_clip_threshold=100.0,
        cross_pass_queries=_rand((4, D), dtype, seed + 13, device=device),
        gate_weights=gates,
    )


def _make_bank(num_tokens, dtype, seed, device="cpu", pass_idx=1):
    v0 = _rand((num_tokens, D), dtype, seed, device=device)
    b1 = _rand((num_tokens, D), dtype, seed + 1, device=device)
    previous = None
    if pass_idx > 0:
        previous = FrozenPassMessages(
            _rand((num_tokens, D), dtype, seed + 2, device=device),
            _rand((num_tokens, D), dtype, seed + 3, device=device),
        )
    bank = LoopStateBank.start_core_pass(
        v0, b1, pass_idx=pass_idx, previous=previous
    )
    return bank, v0, b1, previous


def _plain_postprocess(packed, params):
    num_tokens = packed.shape[0]

    def clip(t):
        norms = torch.sqrt((t * t).sum(dim=-1, keepdim=True))
        scale = torch.clamp(
            params.qk_clip_threshold / norms.clamp_min(1e-6), max=1.0
        )
        return t * scale

    q = clip(
        packed[:, : CONTRACT.q_width]
        .view(num_tokens, CONTRACT.num_query_heads, CONTRACT.head_dimension)
        .float()
    ).to(packed.dtype)
    k = clip(
        packed[
            :, CONTRACT.q_width : CONTRACT.q_width + CONTRACT.k_width
        ]
        .view(
            num_tokens,
            CONTRACT.num_key_value_heads,
            CONTRACT.head_dimension,
        )
        .float()
    ).to(packed.dtype)
    v = packed[:, CONTRACT.q_width + CONTRACT.k_width :].view(
        num_tokens,
        CONTRACT.num_key_value_heads,
        CONTRACT.head_dimension,
    ).float()
    v = v * torch.rsqrt((v * v).mean(dim=-1, keepdim=True) + params.epsilon)
    if params.v_rms_weight is not None:
        v = v * params.v_rms_weight.float()
    return q, k, v.to(packed.dtype)


def _check_attention_intermediates(bank, params, output, dtype):
    sources = bank.visible_sources(6)
    exp_norm_cur, exp_cur_scores, exp_cur_weights, exp_mix = (
        attnres_read_reference(sources, params.attn_reader_query)
    )
    previous = bank.previous_messages
    exp_norm_prev, exp_cross_scores, exp_cross_weights, exp_messages = (
        cross_pass_read_reference(
            previous.b2, previous.b3, params.cross_pass_queries
        )
    )

    state_rtol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    state_atol = 2e-2 if dtype == torch.bfloat16 else 1e-5

    assert output.visit.cache_index == 24
    # Real-model boundary semantics: layer 6 attention reads [v0, B1].
    assert output.current_sources.shape == sources.shape
    torch.testing.assert_close(
        output.current_mix, exp_mix, rtol=state_rtol, atol=state_atol
    )
    torch.testing.assert_close(
        output.current_scores, exp_cur_scores, rtol=1e-4, atol=1e-5
    )
    torch.testing.assert_close(
        output.current_weights, exp_cur_weights, rtol=1e-4, atol=1e-6
    )
    if output.normalised_current_sources is not None:
        torch.testing.assert_close(
            output.normalised_current_sources,
            exp_norm_cur,
            rtol=state_rtol,
            atol=state_atol,
        )
    torch.testing.assert_close(
        output.normalised_prev_sources, exp_norm_prev,
        rtol=state_rtol, atol=state_atol,
    )
    torch.testing.assert_close(
        output.cross_scores, exp_cross_scores, rtol=1e-4, atol=1e-5
    )
    torch.testing.assert_close(
        output.cross_weights, exp_cross_weights, rtol=1e-4, atol=1e-6
    )
    torch.testing.assert_close(
        output.messages, exp_messages, rtol=state_rtol, atol=state_atol
    )

    # Per-stream gate intermediates.
    assert output.gate_debug is not None
    exp_mixed_streams = []
    for stream in (CrossPassStream.Q, CrossPassStream.K, CrossPassStream.V):
        down_w, forget_w, gain_w = params.gate_weights[stream.name]
        ref = message_gate_reference(
            exp_mix,
            exp_messages[:, int(stream)],
            down_w,
            forget_w,
            gain_w,
        )
        exp_mixed_streams.append(ref[7])
        got = output.gate_debug[stream.name]
        # FP32 internals, but computed from BF16-rounded upstream mixes in
        # kernel mode (measured abs diffs ~6e-5), so BF16 gets 1e-4 abs.
        int_rtol = 1e-3 if dtype == torch.bfloat16 else 1e-4
        int_atol = 1e-4 if dtype == torch.bfloat16 else 1e-5
        torch.testing.assert_close(got[2], ref[2], rtol=int_rtol, atol=int_atol)
        torch.testing.assert_close(got[3], ref[3], rtol=int_rtol, atol=int_atol)
        torch.testing.assert_close(got[4], ref[4], rtol=int_rtol, atol=int_atol)
        torch.testing.assert_close(got[5], ref[5], rtol=int_rtol, atol=int_atol)
        torch.testing.assert_close(got[6], ref[6], rtol=int_rtol, atol=int_atol)
        torch.testing.assert_close(
            got[7], ref[7], rtol=state_rtol, atol=state_atol
        )

    exp_mixed_qkv = torch.stack(exp_mixed_streams, dim=1)
    torch.testing.assert_close(
        output.mixed_qkv, exp_mixed_qkv, rtol=state_rtol, atol=state_atol
    )

    exp_inv = torch.rsqrt(
        (exp_mixed_qkv.float() ** 2).mean(dim=-1) + params.epsilon
    )
    torch.testing.assert_close(
        output.inverse_rms, exp_inv, rtol=1e-4, atol=1e-5
    )

    exp_packed = loop_qkv_projection_reference(
        exp_mixed_qkv[:, 0],
        exp_mixed_qkv[:, 1],
        exp_mixed_qkv[:, 2],
        exp_inv[:, 0],
        exp_inv[:, 1],
        exp_inv[:, 2],
        params.stream_norm_weights[0],
        params.stream_norm_weights[1],
        params.stream_norm_weights[2],
        params.qkv_weights[0],
        params.qkv_weights[1],
        params.qkv_weights[2],
    )
    proj_rtol = 2e-2 if dtype == torch.bfloat16 else 1e-2
    proj_atol = 2e-2 if dtype == torch.bfloat16 else 1e-2

    exp_q, exp_k, exp_v = _plain_postprocess(exp_packed, params)
    # packed_qkv semantics (both modes): post-processed concatenation.
    exp_packed_post = torch.cat(
        [
            exp_q.reshape(exp_packed.shape[0], -1),
            exp_k.reshape(exp_packed.shape[0], -1),
            exp_v.reshape(exp_packed.shape[0], -1),
        ],
        dim=1,
    )
    torch.testing.assert_close(
        output.packed_qkv, exp_packed_post, rtol=proj_rtol, atol=proj_atol
    )
    torch.testing.assert_close(
        output.q, exp_q, rtol=proj_rtol, atol=proj_atol
    )
    torch.testing.assert_close(
        output.k, exp_k, rtol=proj_rtol, atol=proj_atol
    )
    torch.testing.assert_close(
        output.v, exp_v, rtol=proj_rtol, atol=proj_atol
    )

    for tensor in (
        output.current_mix,
        output.messages,
        output.mixed_qkv,
        output.packed_qkv,
        output.q,
        output.k,
        output.v,
    ):
        assert torch.isfinite(tensor).all()


@pytest.mark.parametrize("num_tokens", [1, 4])
def test_layer6_pass2_attention_input_reference_mode(num_tokens):
    dtype = torch.bfloat16
    bank, _, _, _ = _make_bank(num_tokens, dtype, seed=100)
    params = _make_params(dtype, seed=200)

    output = build_attention_inputs(
        bank,
        6,
        1,
        params,
        LoopFeatureFlags(),
        return_debug=True,
    )
    _check_attention_intermediates(bank, params, output, dtype)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)
def test_layer6_pass2_attention_input_kernel_mode():
    dtype = torch.bfloat16
    bank, _, _, _ = _make_bank(1, dtype, seed=300, device="cuda")
    params = _make_params(dtype, seed=400, device="cuda")
    flags = LoopFeatureFlags(
        use_custom_attnres_read=True,
        use_custom_cross_pass_read=True,
        use_custom_message_gate=True,
        use_custom_loop_qkv=True,
        use_packed_qkv_postprocess=True,
    )

    output = build_attention_inputs(
        bank, 6, 1, params, flags, return_debug=True
    )
    _check_attention_intermediates(bank, params, output, dtype)


def test_layer6_pass1_bypass_has_no_messages_or_gates():
    dtype = torch.float32
    bank, _, _, _ = _make_bank(4, dtype, seed=500, pass_idx=0)
    params = _make_params(dtype, seed=600)

    output = build_attention_inputs(bank, 6, 0, params, LoopFeatureFlags())

    assert output.messages is None
    assert output.gate_debug is None
    # All three streams receive the identical current mix.
    assert torch.equal(output.mixed_qkv[:, 0], output.current_mix)
    assert torch.equal(output.mixed_qkv[:, 1], output.current_mix)
    assert torch.equal(output.mixed_qkv[:, 2], output.current_mix)
    assert torch.equal(
        output.inverse_rms[:, 0], output.inverse_rms[:, 1]
    )
    assert torch.equal(
        output.inverse_rms[:, 1], output.inverse_rms[:, 2]
    )


def _expected_moe_input(bank, params, attention_output_included=True):
    sources = bank.visible_sources(6)
    _, _, _, current_mix = attnres_read_reference(
        sources, params.moe_reader_query
    )
    previous = bank.previous_messages
    _, _, _, messages = cross_pass_read_reference(
        previous.b2, previous.b3, params.cross_pass_queries
    )
    down_w, forget_w, gain_w = params.gate_weights["MOE"]
    mixed = message_gate_reference(
        current_mix, messages[:, int(CrossPassStream.MOE)],
        down_w, forget_w, gain_w,
    )[7]
    moe_input = (
        mixed.float()
        * torch.rsqrt(
            (mixed.float() ** 2).mean(dim=-1, keepdim=True)
            + params.epsilon
        )
        * params.post_attention_norm_weight.float()
    ).to(mixed.dtype)
    return moe_input


@pytest.mark.parametrize("num_tokens", [1, 4])
def test_layer6_pass2_moe_input_after_attention_update(num_tokens):
    dtype = torch.bfloat16
    bank, _, _, _ = _make_bank(num_tokens, dtype, seed=700)
    params = _make_params(dtype, seed=800)

    attention_inputs = build_attention_inputs(
        bank, 6, 1, params, LoopFeatureFlags()
    )
    attention_output = _rand(
        (num_tokens, D), dtype, seed=801
    )
    bank.update_active_sum(attention_output, layer_idx=6)

    moe = build_moe_inputs(
        bank, 6, 1, params, attention_inputs, LoopFeatureFlags()
    )

    # The active source now contains the attention output.
    assert moe.current_sources.shape == (num_tokens, 3, D)
    assert torch.equal(moe.current_sources[:, 2], attention_output)

    expected = _expected_moe_input(bank, params)
    torch.testing.assert_close(
        moe.moe_input, expected, rtol=2e-2, atol=2e-2
    )
    assert torch.isfinite(moe.moe_input).all()

    # Regression guard: using the pre-attention current mix (the old,
    # wrong reuse) must NOT match.
    pre_sources = torch.stack(
        (bank.v0, bank.completed_blocks[0], torch.zeros_like(bank.v0)),
        dim=1,
    )
    _, _, _, pre_mix = attnres_read_reference(
        pre_sources, params.moe_reader_query
    )
    down_w, forget_w, gain_w = params.gate_weights["MOE"]
    wrong_mixed = message_gate_reference(
        pre_mix,
        attention_inputs.messages[:, int(CrossPassStream.MOE)],
        down_w,
        forget_w,
        gain_w,
    )[7]
    wrong_input = (
        wrong_mixed.float()
        * torch.rsqrt(
            (wrong_mixed.float() ** 2).mean(dim=-1, keepdim=True)
            + params.epsilon
        )
        * params.post_attention_norm_weight.float()
    ).to(wrong_mixed.dtype)
    difference = (
        moe.moe_input.float() - wrong_input.float()
    ).abs().max().item()
    assert difference > 1e-2


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)
def test_layer6_pass2_moe_input_kernel_mode():
    dtype = torch.bfloat16
    bank, _, _, _ = _make_bank(1, dtype, seed=900, device="cuda")
    params = _make_params(dtype, seed=1000, device="cuda")
    flags = LoopFeatureFlags(
        use_custom_attnres_read=True,
        use_custom_cross_pass_read=True,
        use_custom_message_gate=True,
        use_custom_loop_qkv=True,
        use_packed_qkv_postprocess=True,
    )

    attention_inputs = build_attention_inputs(
        bank, 6, 1, params, flags
    )
    attention_output = _rand((1, D), dtype, seed=1001, device="cuda")
    bank.update_active_sum(attention_output, layer_idx=6)
    moe = build_moe_inputs(bank, 6, 1, params, attention_inputs, flags)

    expected = _expected_moe_input(bank, params)
    torch.testing.assert_close(
        moe.moe_input, expected, rtol=2e-2, atol=2e-2
    )
