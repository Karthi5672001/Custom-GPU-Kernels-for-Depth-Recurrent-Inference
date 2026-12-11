"""Tests for the cross-pass B2/B3 reader reference (Milestone 5).

The expected values come from a second, plainly written expression
(per-stream loops, explicit two-source softmax) that shares no helper
functions with the implementation, so the implementation is not tested
against itself.

Tolerances are set from measured errors on this grid (RTX/CPU FP32 math is
identical here since the reference is pure PyTorch): FP32 message error
1.8e-6 max; BF16 message error 7.8e-3 = 1 ULP at magnitude 1.0, hence
rtol/atol 2e-2 for BF16 outputs only.  Scores and weights are FP32 in both
dtypes and keep tight tolerances.
"""

from __future__ import annotations

import math

import pytest
import torch

from loop.contract import (
    CONTRACT,
    CROSS_PASS_QUERY_INDEX,
    CROSS_PASS_QUERY_ORDER,
    CrossPassStream,
)
from reference.cross_pass_read_reference import (
    cross_pass_read_reference,
)

D = CONTRACT.hidden_size
DTYPES = (torch.float32, torch.bfloat16)
TOKEN_COUNTS = (1, 4, 17, 128)
NUM_STREAMS = 4


def _random(shape, dtype, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(
        shape,
        generator=generator,
        dtype=torch.float32,
    ).to(dtype)


def _plain_expected(b2, b3, queries, epsilon=1e-6):
    """Independent plain expression for the cross-pass read.

    Written with per-source normalisation and an explicit per-stream loop;
    deliberately does not reuse the implementation's einsum formulation.
    """
    dtype = b2.dtype

    normalised_sources_list = []
    for source in (b2, b3):
        source_fp32 = source.float()
        normalised_sources_list.append(
            source_fp32
            * torch.rsqrt(
                torch.mean(source_fp32 * source_fp32, dim=-1, keepdim=True)
                + epsilon
            )
        )
    norm_b2, norm_b3 = normalised_sources_list

    scores_per_stream = []
    weights_per_stream = []
    messages_per_stream = []
    for stream in range(NUM_STREAMS):
        query = queries[stream].float()
        score_b2 = (norm_b2 * query).sum(dim=-1) / math.sqrt(D)
        score_b3 = (norm_b3 * query).sum(dim=-1) / math.sqrt(D)
        scores = torch.stack((score_b2, score_b3), dim=-1)
        weights = torch.softmax(scores, dim=-1)
        message = weights[:, 0:1] * norm_b2 + weights[:, 1:2] * norm_b3
        scores_per_stream.append(scores)
        weights_per_stream.append(weights)
        messages_per_stream.append(message)

    return (
        torch.stack(normalised_sources_list, dim=1).to(dtype),
        torch.stack(scores_per_stream, dim=1),
        torch.stack(weights_per_stream, dim=1),
        torch.stack(messages_per_stream, dim=1).to(dtype),
    )


def _normalise(x, epsilon=1e-6):
    x_fp32 = x.float()
    return x_fp32 * torch.rsqrt(
        torch.mean(x_fp32 * x_fp32, dim=-1, keepdim=True) + epsilon
    )


def _output_tolerances(dtype):
    if dtype == torch.bfloat16:
        # Measured max message error 7.8e-3 (1 ULP near 1.0).
        return 2e-2, 2e-2
    # Measured max FP32 message error 1.8e-6.
    return 1e-5, 1e-5


def _assert_matches_plain(b2, b3, queries):
    normalised, scores, weights, messages = cross_pass_read_reference(
        b2,
        b3,
        queries,
    )
    exp_normalised, exp_scores, exp_weights, exp_messages = _plain_expected(
        b2,
        b3,
        queries,
    )

    rtol, atol = _output_tolerances(b2.dtype)
    torch.testing.assert_close(
        normalised, exp_normalised, rtol=rtol, atol=atol
    )
    torch.testing.assert_close(
        messages, exp_messages, rtol=rtol, atol=atol
    )
    torch.testing.assert_close(scores, exp_scores, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(weights, exp_weights, rtol=1e-4, atol=1e-6)
    return normalised, scores, weights, messages


def test_stream_enumeration_order():
    assert CrossPassStream.Q == 0
    assert CrossPassStream.K == 1
    assert CrossPassStream.V == 2
    assert CrossPassStream.MOE == 3

    assert CROSS_PASS_QUERY_ORDER == ("Q", "K", "V", "MOE")
    assert CROSS_PASS_QUERY_INDEX == {
        "Q": 0,
        "K": 1,
        "V": 2,
        "MOE": 3,
    }
    for stream in CrossPassStream:
        assert CROSS_PASS_QUERY_INDEX[stream.name] == int(stream)
        assert CROSS_PASS_QUERY_ORDER[int(stream)] == stream.name


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
@pytest.mark.parametrize("num_tokens", TOKEN_COUNTS)
def test_random_inputs_match_plain_expression(num_tokens, dtype):
    b2 = _random((num_tokens, D), dtype, seed=num_tokens)
    b3 = _random((num_tokens, D), dtype, seed=num_tokens + 1000)
    queries = _random((NUM_STREAMS, D), dtype, seed=num_tokens + 2000)

    normalised, scores, weights, messages = _assert_matches_plain(
        b2,
        b3,
        queries,
    )

    assert normalised.shape == (num_tokens, 2, D)
    assert scores.shape == (num_tokens, NUM_STREAMS, 2)
    assert weights.shape == (num_tokens, NUM_STREAMS, 2)
    assert messages.shape == (num_tokens, NUM_STREAMS, D)

    assert normalised.dtype == dtype
    assert messages.dtype == dtype
    assert scores.dtype == torch.float32
    assert weights.dtype == torch.float32

    for tensor in (normalised, scores, weights, messages):
        assert torch.isfinite(tensor).all()

    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(num_tokens, NUM_STREAMS),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_identical_sources(dtype):
    num_tokens = 17
    base = _random((num_tokens, D), dtype, seed=11)
    queries = _random((NUM_STREAMS, D), dtype, seed=12)

    normalised, scores, weights, messages = _assert_matches_plain(
        base,
        base.clone(),
        queries,
    )

    # Identical sources have identical scores and uniform weights, and
    # every stream's message is the common normalised source.
    torch.testing.assert_close(
        scores[:, :, 0],
        scores[:, :, 1],
        rtol=1e-5,
        atol=1e-6,
    )
    torch.testing.assert_close(
        weights,
        torch.full_like(weights, 0.5),
        rtol=1e-5,
        atol=1e-6,
    )
    rtol, atol = _output_tolerances(dtype)
    for stream in range(NUM_STREAMS):
        torch.testing.assert_close(
            messages[:, stream],
            normalised[:, 0],
            rtol=rtol,
            atol=atol,
        )


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_zero_b2_nonzero_b3(dtype):
    num_tokens = 17
    b2 = torch.zeros((num_tokens, D), dtype=dtype)
    b3 = _random((num_tokens, D), dtype, seed=21)
    queries = _random((NUM_STREAMS, D), dtype, seed=22)

    normalised, scores, weights, messages = _assert_matches_plain(
        b2,
        b3,
        queries,
    )

    assert torch.equal(normalised[:, 0], torch.zeros_like(normalised[:, 0]))
    assert torch.equal(
        scores[:, :, 0],
        torch.zeros(num_tokens, NUM_STREAMS),
    )
    assert torch.isfinite(messages).all()

    # Message is the B3 weight times the normalised B3 only.
    expected = (
        weights[:, :, 1].unsqueeze(-1) * normalised[:, 1].unsqueeze(1)
    ).to(messages.dtype)
    rtol, atol = _output_tolerances(dtype)
    torch.testing.assert_close(messages, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_nonzero_b2_zero_b3(dtype):
    num_tokens = 17
    b2 = _random((num_tokens, D), dtype, seed=31)
    b3 = torch.zeros((num_tokens, D), dtype=dtype)
    queries = _random((NUM_STREAMS, D), dtype, seed=32)

    normalised, scores, weights, messages = _assert_matches_plain(
        b2,
        b3,
        queries,
    )

    assert torch.equal(normalised[:, 1], torch.zeros_like(normalised[:, 1]))
    assert torch.equal(
        scores[:, :, 1],
        torch.zeros(num_tokens, NUM_STREAMS),
    )
    assert torch.isfinite(messages).all()

    expected = (
        weights[:, :, 0].unsqueeze(-1) * normalised[:, 0].unsqueeze(1)
    ).to(messages.dtype)
    rtol, atol = _output_tolerances(dtype)
    torch.testing.assert_close(messages, expected, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_both_sources_zero(dtype):
    num_tokens = 4
    b2 = torch.zeros((num_tokens, D), dtype=dtype)
    b3 = torch.zeros((num_tokens, D), dtype=dtype)
    queries = _random((NUM_STREAMS, D), dtype, seed=41)

    normalised, scores, weights, messages = _assert_matches_plain(
        b2,
        b3,
        queries,
    )

    assert torch.equal(normalised, torch.zeros_like(normalised))
    assert torch.equal(scores, torch.zeros_like(scores))
    torch.testing.assert_close(
        weights,
        torch.full_like(weights, 0.5),
        rtol=0.0,
        atol=0.0,
    )
    assert torch.equal(messages, torch.zeros_like(messages))


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_identical_query_vectors(dtype):
    num_tokens = 17
    b2 = _random((num_tokens, D), dtype, seed=51)
    b3 = _random((num_tokens, D), dtype, seed=52)
    single_query = _random((1, D), dtype, seed=53)
    queries = single_query.repeat(NUM_STREAMS, 1).contiguous()

    _, scores, weights, messages = _assert_matches_plain(b2, b3, queries)

    for stream in range(1, NUM_STREAMS):
        torch.testing.assert_close(
            scores[:, stream],
            scores[:, 0],
            rtol=1e-5,
            atol=1e-6,
        )
        torch.testing.assert_close(
            weights[:, stream],
            weights[:, 0],
            rtol=1e-5,
            atol=1e-6,
        )
        torch.testing.assert_close(
            messages[:, stream],
            messages[:, 0],
            rtol=_output_tolerances(dtype)[0],
            atol=_output_tolerances(dtype)[1],
        )


@pytest.mark.parametrize(
    "favoured_source",
    [0, 1],
    ids=["B2", "B3"],
)
def test_query_strongly_favouring_one_source(favoured_source):
    dtype = torch.float32
    b2 = _random((1, D), dtype, seed=61)
    b3 = _random((1, D), dtype, seed=62)
    queries = torch.zeros((NUM_STREAMS, D), dtype=dtype)
    target = _normalise(b2 if favoured_source == 0 else b3)[0]
    queries[CrossPassStream.Q] = target * 10.0

    normalised, scores, weights, messages = cross_pass_read_reference(
        b2,
        b3,
        queries,
    )

    assert weights[0, CrossPassStream.Q, favoured_source].item() > 0.999
    other = 1 - favoured_source
    assert weights[0, CrossPassStream.Q, other].item() < 0.001

    torch.testing.assert_close(
        messages[0, CrossPassStream.Q],
        normalised[0, favoured_source],
        rtol=1e-5,
        atol=1e-5,
    )

    # Zero queries on the other streams give uniform weights there.
    for stream in (
        CrossPassStream.K,
        CrossPassStream.V,
        CrossPassStream.MOE,
    ):
        torch.testing.assert_close(
            weights[0, stream],
            torch.full((2,), 0.5),
            rtol=0.0,
            atol=0.0,
        )


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_extreme_score_difference(dtype):
    b2 = _random((1, D), dtype, seed=71)
    b3 = _random((1, D), dtype, seed=72)
    queries = torch.zeros((NUM_STREAMS, D), dtype=dtype)
    queries[CrossPassStream.Q] = (_normalise(b2)[0] * 1000.0).to(dtype)

    normalised, scores, weights, messages = cross_pass_read_reference(
        b2,
        b3,
        queries,
    )

    for tensor in (normalised, scores, weights, messages):
        assert torch.isfinite(tensor).all()

    assert weights[0, CrossPassStream.Q, 0].item() > 0.999999
    assert weights[0, CrossPassStream.Q, 1].item() < 1e-6
    rtol, atol = _output_tolerances(dtype)
    torch.testing.assert_close(
        messages[0, CrossPassStream.Q],
        normalised[0, 0],
        rtol=rtol,
        atol=atol,
    )


def test_positive_source_scaling_invariance():
    dtype = torch.float32
    num_tokens = 17
    b2 = _random((num_tokens, D), dtype, seed=81)
    b3 = _random((num_tokens, D), dtype, seed=82)
    queries = _random((NUM_STREAMS, D), dtype, seed=83) * 0.1

    base = cross_pass_read_reference(b2, b3, queries)
    scaled = cross_pass_read_reference(b2 * 7.0, b3 * 0.25, queries)

    # Positive rescaling leaves the normalised sources unchanged up to the
    # epsilon term (measured effect ~3e-5 at scale 0.25), so use 1e-4.
    for actual, expected in zip(base, scaled):
        torch.testing.assert_close(
            actual,
            expected,
            rtol=1e-4,
            atol=1e-4,
        )


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_source_order_preserved(dtype):
    num_tokens = 17
    b2 = _random((num_tokens, D), dtype, seed=91)
    b3 = _random((num_tokens, D), dtype, seed=92)
    queries = _random((NUM_STREAMS, D), dtype, seed=93)

    normalised, scores, weights, messages = cross_pass_read_reference(
        b2,
        b3,
        queries,
    )
    swapped_normalised, swapped_scores, swapped_weights, swapped_messages = (
        cross_pass_read_reference(b3, b2, queries)
    )

    # Source 0 is always the first input, source 1 the second.
    torch.testing.assert_close(
        swapped_normalised[:, 0],
        normalised[:, 1],
        rtol=_output_tolerances(dtype)[0],
        atol=_output_tolerances(dtype)[1],
    )
    torch.testing.assert_close(
        swapped_normalised[:, 1],
        normalised[:, 0],
        rtol=_output_tolerances(dtype)[0],
        atol=_output_tolerances(dtype)[1],
    )
    torch.testing.assert_close(
        swapped_scores,
        scores.flip(-1),
        rtol=1e-4,
        atol=1e-6,
    )
    torch.testing.assert_close(
        swapped_weights,
        weights.flip(-1),
        rtol=1e-4,
        atol=1e-6,
    )
    # Messages are invariant under the swap.
    torch.testing.assert_close(
        swapped_messages,
        messages,
        rtol=_output_tolerances(dtype)[0],
        atol=_output_tolerances(dtype)[1],
    )


def test_invalid_shapes_and_counts():
    dtype = torch.float32
    b2 = _random((4, D), dtype, seed=101)
    b3 = _random((4, D), dtype, seed=102)
    queries = _random((NUM_STREAMS, D), dtype, seed=103)

    with pytest.raises(ValueError):
        cross_pass_read_reference(b2, b3[:3], queries)

    with pytest.raises(ValueError):
        cross_pass_read_reference(b2, b3, queries[:3])

    with pytest.raises(ValueError):
        cross_pass_read_reference(b2, b3, queries[:, :-1])

    with pytest.raises(ValueError):
        cross_pass_read_reference(b2[:, :-1], b3[:, :-1], queries)

    with pytest.raises(ValueError):
        cross_pass_read_reference(b2.unsqueeze(1), b3, queries)

    with pytest.raises(ValueError):
        cross_pass_read_reference(
            b2,
            b3,
            queries.unsqueeze(0),
        )


def test_invalid_dtype_combinations():
    b2 = _random((4, D), torch.float32, seed=111)
    b3 = _random((4, D), torch.bfloat16, seed=112)
    queries = _random((NUM_STREAMS, D), torch.float32, seed=113)

    with pytest.raises(TypeError):
        cross_pass_read_reference(b2, b3, queries)

    b3_fp32 = b3.float()
    queries_bf16 = queries.to(torch.bfloat16)
    with pytest.raises(TypeError):
        cross_pass_read_reference(b2, b3_fp32, queries_bf16)

    with pytest.raises(TypeError):
        cross_pass_read_reference(
            b2.to(torch.int32),
            b3_fp32.to(torch.int32),
            queries.to(torch.int32),
        )


@pytest.mark.parametrize("epsilon", [0.0, -1e-6, float("inf"), float("nan")])
def test_invalid_epsilon(epsilon):
    dtype = torch.float32
    b2 = _random((1, D), dtype, seed=121)
    b3 = _random((1, D), dtype, seed=122)
    queries = _random((NUM_STREAMS, D), dtype, seed=123)

    with pytest.raises(ValueError):
        cross_pass_read_reference(b2, b3, queries, epsilon=epsilon)


def test_non_contiguous_hidden_dimension_is_rejected():
    dtype = torch.float32
    b2 = _random((4, 2 * D), dtype, seed=131)[:, ::2]
    b3 = _random((4, D), dtype, seed=132)
    queries = _random((NUM_STREAMS, D), dtype, seed=133)
    assert b2.stride(-1) == 2

    with pytest.raises(ValueError):
        cross_pass_read_reference(b2, b3, queries)
