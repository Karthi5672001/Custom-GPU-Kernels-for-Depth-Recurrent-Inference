"""Regression tests for the zero-active-source AttnRes semantics.

Verified decision (see docs/loop_contract.md): the active block sum is
always a visible AttnRes source, including when it is still the zero vector
at the first layer of a block.  The zero source normalises to zero and
scores 0, but its ``exp(0)`` term enters the softmax denominator, so
omitting it changes every mixture.

There is no pre-existing model reference implementation in this repository
to inspect for the source-list construction; these tests pin the semantics
from the supplied specification equations (source counts ``S in
{2, 3, 4, 5}`` at every layer, layer 0 seeing ``v0`` plus zero active).

Each case computes the expected mixture by hand from the equation --
including the zero source in the softmax -- and checks the reference
implementation against it.
"""

from __future__ import annotations

import math

import pytest
import torch

from kernels.attnres_read import attnres_read
from loop.contract import CONTRACT
from loop.state_bank import FrozenPassMessages, LoopStateBank
from reference.attnres_read_reference import attnres_read_reference

D = CONTRACT.hidden_size
T = 4
EPSILON = 1e-6


def _random(shape, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(
        shape,
        generator=generator,
        dtype=torch.float32,
    )


def _query(seed=123):
    # Small query so scores stay near 0 and the zero source's dilution of
    # the softmax denominator is clearly visible (weight ~ 1/(S) scale).
    return _random((D,), seed) * 0.1


def _expected_including_zero(sources, query):
    """Hand-computed AttnRes read including every source in ``sources``."""
    states = sources.float()
    normalised = states * torch.rsqrt(
        torch.mean(states * states, dim=-1, keepdim=True) + EPSILON
    )
    scores = torch.einsum(
        "tsd,d->ts",
        normalised,
        query.float(),
    ) / math.sqrt(D)
    weights = torch.softmax(scores, dim=-1)
    mixed = (normalised * weights.unsqueeze(-1)).sum(dim=1)
    return normalised, scores, weights, mixed


def _assert_matches_hand_computation(sources, query):
    normalised, scores, weights, mixed = attnres_read_reference(
        sources,
        query,
    )
    exp_normalised, exp_scores, exp_weights, exp_mixed = (
        _expected_including_zero(sources, query)
    )

    torch.testing.assert_close(
        normalised, exp_normalised, rtol=1e-6, atol=1e-6
    )
    torch.testing.assert_close(scores, exp_scores, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(weights, exp_weights, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(mixed, exp_mixed, rtol=1e-5, atol=1e-6)
    return normalised, scores, weights, mixed


def _assert_zero_dilutes(sources, query, zero_index):
    """The mixture must differ from the omit-the-zero-source mixture."""
    _, _, _, mixed = _assert_matches_hand_computation(sources, query)

    keep = [j for j in range(sources.shape[1]) if j != zero_index]
    _, _, _, omit_mixed = _expected_including_zero(
        sources[:, keep],
        query,
    )
    difference = (mixed - omit_mixed).abs().max().item()
    assert difference > 1e-2, (
        "zero source had no effect on the mixture; the omit-zero "
        "semantics would (incorrectly) match"
    )


def _previous_bank():
    return FrozenPassMessages(
        _random((T, D), seed=201),
        _random((T, D), seed=202),
    )


def test_layer0_attention_read_includes_zero_active():
    v0 = _random((T, D), seed=1)
    query = _query()
    bank = LoopStateBank(v0)

    sources = bank.visible_sources(0)
    assert sources.shape == (T, 2, D)
    assert bank.visible_source_names(0) == ("v0", "active_B1")
    assert torch.equal(sources[:, 0], v0)
    assert torch.equal(sources[:, 1], torch.zeros_like(v0))

    normalised, scores, weights, mixed = _assert_matches_hand_computation(
        sources,
        query,
    )

    # Parameter-free RMSNorm maps the zero source safely to zero.
    assert torch.equal(normalised[:, 1], torch.zeros_like(v0))
    assert torch.equal(scores[:, 1], torch.zeros(T))
    assert torch.isfinite(mixed).all()

    # Omit-zero would give the single source weight 1; including the zero
    # source dilutes it strictly below 1.
    assert (weights[:, 0] < 1.0).all()
    _assert_zero_dilutes(sources, query, zero_index=1)


def test_layer6_pass1_attention_read_includes_zero_active():
    v0 = _random((T, D), seed=2)
    b1 = _random((T, D), seed=3)
    query = _query()
    bank = LoopStateBank.start_core_pass(v0, b1, pass_idx=0)

    sources = bank.visible_sources(6)
    assert sources.shape == (T, 3, D)
    assert bank.visible_source_names(6) == ("v0", "B1", "active_B2")
    assert torch.equal(sources[:, 2], torch.zeros_like(v0))

    normalised, scores, weights, mixed = (
        _assert_matches_hand_computation(sources, query)
    )
    assert torch.equal(normalised[:, 2], torch.zeros_like(v0))
    assert torch.equal(scores[:, 2], torch.zeros(T))
    _assert_zero_dilutes(sources, query, zero_index=2)


def test_layer6_pass2_attention_read_includes_zero_active():
    v0 = _random((T, D), seed=4)
    b1 = _random((T, D), seed=5)
    previous = _previous_bank()
    query = _query()
    bank = LoopStateBank.start_core_pass(
        v0,
        b1,
        pass_idx=1,
        previous=previous,
    )

    sources = bank.visible_sources(6)
    # Three current-depth sources: v0, completed B1, zero active B2.
    # The frozen previous-pass bank feeds cross-pass messages only and is
    # not part of the current-depth source list.
    assert sources.shape == (T, 3, D)
    assert torch.equal(sources[:, 0], v0)
    assert torch.equal(sources[:, 1], b1)
    assert torch.equal(sources[:, 2], torch.zeros_like(v0))
    assert not torch.equal(sources[:, 2], previous.b2)
    assert not torch.equal(sources[:, 2], previous.b3)

    normalised, scores, weights, mixed = (
        _assert_matches_hand_computation(sources, query)
    )
    assert torch.equal(normalised[:, 2], torch.zeros_like(v0))
    assert torch.equal(scores[:, 2], torch.zeros(T))
    _assert_zero_dilutes(sources, query, zero_index=2)


def test_layer12_pass2_attention_read_includes_zero_active():
    v0 = _random((T, D), seed=6)
    b1 = _random((T, D), seed=7)
    query = _query()
    bank = LoopStateBank.start_core_pass(
        v0,
        b1,
        pass_idx=1,
        previous=_previous_bank(),
    )

    for layer_idx in range(6, 12):
        bank.update_active_sum(
            _random((T, D), seed=100 + layer_idx),
            layer_idx=layer_idx,
        )
    bank.complete_b2()

    sources = bank.visible_sources(12)
    assert sources.shape == (T, 4, D)
    assert bank.visible_source_names(12) == (
        "v0",
        "B1",
        "B2",
        "active_B3",
    )
    assert torch.equal(sources[:, 2], bank.completed_blocks[1])
    assert torch.equal(sources[:, 3], torch.zeros_like(v0))

    normalised, scores, weights, mixed = (
        _assert_matches_hand_computation(sources, query)
    )
    assert torch.equal(normalised[:, 3], torch.zeros_like(v0))
    assert torch.equal(scores[:, 3], torch.zeros(T))
    _assert_zero_dilutes(sources, query, zero_index=3)


def test_layer6_pass2_moe_read_after_attention_update():
    v0 = _random((T, D), seed=8)
    b1 = _random((T, D), seed=9)
    query = _query()
    bank = LoopStateBank.start_core_pass(
        v0,
        b1,
        pass_idx=1,
        previous=_previous_bank(),
    )

    count_before = bank.current_source_count(6)
    attention_update = _random((T, D), seed=300)
    bank.update_active_sum(attention_update, layer_idx=6)

    sources = bank.visible_sources(6)
    # Same source count as the attention read; the active source now holds
    # the attention output instead of zero.
    assert bank.current_source_count(6) == count_before == 3
    assert sources.shape == (T, 3, D)
    assert torch.equal(sources[:, 0], v0)
    assert torch.equal(sources[:, 1], b1)
    assert torch.equal(sources[:, 2], attention_update)

    _assert_matches_hand_computation(sources, query)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)
@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16],
    ids=lambda d: str(d),
)
def test_kernel_layer6_pass2_matches_reference_with_zero_active(dtype):
    v0 = _random((T, D), seed=10).to(dtype)
    b1 = _random((T, D), seed=11).to(dtype)
    query = _query(seed=124).to(dtype)
    bank = LoopStateBank.start_core_pass(
        v0,
        b1,
        pass_idx=1,
        previous=FrozenPassMessages(
            _random((T, D), seed=203).to(dtype),
            _random((T, D), seed=204).to(dtype),
        ),
    )

    sources = bank.visible_sources(6).cuda()
    query_cuda = query.cuda()

    _, ref_scores, ref_weights, ref_mixed = attnres_read_reference(
        sources,
        query_cuda,
    )
    mixed, scores, weights = attnres_read(
        sources,
        query_cuda,
        return_debug=True,
    )

    assert sources.shape == (T, 3, D)
    assert torch.equal(scores[:, 2], torch.zeros(T, device="cuda"))

    if dtype == torch.bfloat16:
        output_rtol, output_atol = 2e-2, 2e-2
    else:
        output_rtol, output_atol = 1e-4, 1e-5

    torch.testing.assert_close(
        mixed,
        ref_mixed,
        rtol=output_rtol,
        atol=output_atol,
    )
    torch.testing.assert_close(
        weights,
        ref_weights,
        rtol=1e-4,
        atol=1e-5,
    )
    torch.testing.assert_close(
        scores,
        ref_scores,
        rtol=1e-4,
        atol=1e-4,
    )
