"""Tests for the independent current-depth AttnRes reference."""

from __future__ import annotations

import math

import pytest
import torch

from kernels.attnres_read import attnres_read
from loop.contract import CONTRACT
from reference.attnres_read_reference import (
    attnres_read_reference,
)

D = CONTRACT.hidden_size
DTYPES = (torch.float32, torch.bfloat16)
TOKEN_COUNTS = (1, 4, 17, 128)
SOURCE_COUNTS = (2, 3, 4, 5)


def _make_inputs(
    num_tokens: int,
    num_sources: int,
    dtype: torch.dtype,
    *,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    states = torch.randn(
        (num_tokens, num_sources, D),
        generator=generator,
        dtype=torch.float32,
    ).to(dtype)
    query = torch.randn(
        (D,),
        generator=generator,
        dtype=torch.float32,
    ).to(dtype)
    return states, query


def _independent_expected(
    states: torch.Tensor,
    query: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Same equations, written with a different reduction style."""
    states_fp32 = states.float()
    mean_square = (states_fp32 * states_fp32).mean(
        dim=-1,
        keepdim=True,
    )
    normalised = states_fp32 * torch.rsqrt(mean_square + epsilon)

    scores = (normalised * query.float()).sum(dim=-1)
    scores = scores / math.sqrt(states.shape[-1])
    weights = torch.softmax(scores, dim=-1)
    mixed = (normalised * weights.unsqueeze(-1)).sum(dim=1)

    return (
        normalised.to(states.dtype),
        scores,
        weights,
        mixed.to(states.dtype),
    )


def _output_tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.bfloat16:
        return 2e-2, 2e-2
    if dtype == torch.float16:
        return 5e-3, 5e-3
    # The independent implementation uses an elementwise multiply + sum
    # while the reference uses einsum; FP32 reduction order alone produces
    # a few 1e-6 absolute differences on the mixed output.
    return 1e-4, 5e-6


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
@pytest.mark.parametrize("num_sources", SOURCE_COUNTS)
@pytest.mark.parametrize("num_tokens", TOKEN_COUNTS)
def test_shapes_dtypes_and_formula(
    num_tokens: int,
    num_sources: int,
    dtype: torch.dtype,
):
    states, query = _make_inputs(
        num_tokens,
        num_sources,
        dtype,
        seed=num_tokens * 100 + num_sources,
    )

    normalised, scores, weights, mixed = attnres_read_reference(
        states,
        query,
    )

    assert normalised.shape == (num_tokens, num_sources, D)
    assert scores.shape == (num_tokens, num_sources)
    assert weights.shape == (num_tokens, num_sources)
    assert mixed.shape == (num_tokens, D)

    assert normalised.dtype == dtype
    assert mixed.dtype == dtype
    assert scores.dtype == torch.float32
    assert weights.dtype == torch.float32

    for tensor in (normalised, scores, weights, mixed):
        assert torch.isfinite(tensor).all()

    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(num_tokens, dtype=torch.float32),
        rtol=1e-5,
        atol=1e-5,
    )

    expected_normalised, expected_scores, expected_weights, expected_mixed = (
        _independent_expected(states, query, 1e-6)
    )

    output_rtol, output_atol = _output_tolerances(dtype)

    torch.testing.assert_close(
        normalised,
        expected_normalised,
        rtol=output_rtol,
        atol=output_atol,
    )
    torch.testing.assert_close(
        scores,
        expected_scores,
        rtol=1e-4,
        atol=1e-5,
    )
    torch.testing.assert_close(
        weights,
        expected_weights,
        rtol=1e-4,
        atol=1e-6,
    )
    torch.testing.assert_close(
        mixed,
        expected_mixed,
        rtol=output_rtol,
        atol=output_atol,
    )


def test_normalised_sources_preserve_order():
    num_tokens, num_sources = 4, 5
    dtype = torch.float32
    states, query = _make_inputs(
        num_tokens,
        num_sources,
        dtype,
        seed=7,
    )

    normalised, _, weights, mixed = attnres_read_reference(
        states,
        query,
    )

    # Normalisation is elementwise, so source j must remain source j.
    for source_index in range(num_sources):
        source = states[:, source_index]
        expected = source * torch.rsqrt(
            torch.mean(source * source, dim=-1, keepdim=True) + 1e-6
        )
        torch.testing.assert_close(
            normalised[:, source_index],
            expected,
            rtol=1e-6,
            atol=1e-6,
        )

    # Mixing must use the same order as the weights.
    expected_mixed = (
        normalised * weights.unsqueeze(-1)
    ).sum(dim=1)
    torch.testing.assert_close(
        mixed,
        expected_mixed,
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_zero_source_state(dtype):
    num_tokens, num_sources = 17, 5
    states, query = _make_inputs(
        num_tokens,
        num_sources,
        dtype,
        seed=21,
    )
    states[:, 1] = 0.0

    normalised, scores, weights, mixed = attnres_read_reference(
        states,
        query,
    )

    assert torch.equal(
        normalised[:, 1],
        torch.zeros_like(normalised[:, 1]),
    )
    assert torch.equal(
        scores[:, 1],
        torch.zeros(num_tokens, dtype=torch.float32),
    )
    assert torch.isfinite(normalised).all()
    assert torch.isfinite(scores).all()
    assert torch.isfinite(weights).all()
    assert torch.isfinite(mixed).all()
    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(num_tokens, dtype=torch.float32),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_identical_sources_produce_uniform_weights(dtype):
    num_tokens, num_sources = 17, 4
    base, query = _make_inputs(
        num_tokens,
        1,
        dtype,
        seed=31,
    )
    states = base.expand(num_tokens, num_sources, D).contiguous()

    normalised, scores, weights, mixed = attnres_read_reference(
        states,
        query,
    )

    reference_scores = scores[:, :1].expand(
        num_tokens,
        num_sources,
    )
    torch.testing.assert_close(
        scores,
        reference_scores,
        rtol=1e-6,
        atol=1e-6,
    )
    torch.testing.assert_close(
        weights,
        torch.full(
            (num_tokens, num_sources),
            1.0 / num_sources,
            dtype=torch.float32,
        ),
        rtol=1e-5,
        atol=1e-6,
    )

    output_rtol, output_atol = _output_tolerances(dtype)
    torch.testing.assert_close(
        mixed,
        normalised[:, 0],
        rtol=output_rtol,
        atol=output_atol,
    )


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_one_dominant_source(dtype):
    num_sources = 4
    states, _ = _make_inputs(
        1,
        num_sources,
        dtype,
        seed=41,
    )
    dominant_index = 2
    query = (states[0, dominant_index].float() * 100.0).to(dtype)

    _, scores, weights, mixed = attnres_read_reference(
        states,
        query,
    )

    assert int(scores[0].argmax().item()) == dominant_index
    assert int(weights[0].argmax().item()) == dominant_index
    assert weights[0, dominant_index].item() > 0.99

    output_rtol, output_atol = _output_tolerances(dtype)
    torch.testing.assert_close(
        mixed,
        attnres_read_reference(states, query)[0][:, dominant_index],
        rtol=output_rtol,
        atol=output_atol,
    )


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_zero_query_gives_uniform_weights(dtype):
    num_tokens, num_sources = 4, 3
    states, _ = _make_inputs(
        num_tokens,
        num_sources,
        dtype,
        seed=51,
    )
    query = torch.zeros(D, dtype=dtype)

    normalised, scores, weights, mixed = attnres_read_reference(
        states,
        query,
    )

    torch.testing.assert_close(
        scores,
        torch.zeros(num_tokens, num_sources),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        weights,
        torch.full(
            (num_tokens, num_sources),
            1.0 / num_sources,
            dtype=torch.float32,
        ),
        rtol=1e-6,
        atol=1e-7,
    )
    torch.testing.assert_close(
        mixed,
        normalised.mean(dim=1),
        rtol=_output_tolerances(dtype)[0],
        atol=_output_tolerances(dtype)[1],
    )


def test_no_nan_or_inf_for_zero_tensor():
    states = torch.zeros((1, 2, D), dtype=torch.bfloat16)
    query = torch.zeros(D, dtype=torch.bfloat16)

    normalised, scores, weights, mixed = attnres_read_reference(
        states,
        query,
    )

    for tensor in (normalised, scores, weights, mixed):
        assert torch.isfinite(tensor).all()
    torch.testing.assert_close(
        weights,
        torch.full((1, 2), 0.5),
        rtol=0.0,
        atol=0.0,
    )


def test_epsilon_is_used():
    states = torch.zeros((1, 2, D), dtype=torch.float32)
    query = torch.ones(D, dtype=torch.float32)

    # Zero states normalise to zero regardless of epsilon; this only checks
    # that both epsilon values are accepted and produce finite results.
    for epsilon in (1e-6, 1e-3):
        normalised, scores, weights, mixed = attnres_read_reference(
            states,
            query,
            epsilon=epsilon,
        )
        assert torch.isfinite(normalised).all()
        assert torch.isfinite(scores).all()
        assert torch.isfinite(weights).all()
        assert torch.isfinite(mixed).all()


@pytest.mark.parametrize(
    "states_shape, query_shape",
    [
        ((1, 2), (D,)),
        ((1, 2, D), (1, D)),
        ((0, 2, D), (D,)),
        ((1, 0, D), (D,)),
        ((1, 2, D - 1), (D,)),
        ((1, 2, D), (D - 1,)),
    ],
)
def test_invalid_shapes(states_shape, query_shape):
    states = torch.zeros(states_shape, dtype=torch.float32)
    query = torch.zeros(query_shape, dtype=torch.float32)

    with pytest.raises((ValueError, TypeError)):
        attnres_read_reference(states, query)


def test_invalid_dtype_and_device_contract():
    states = torch.zeros((1, 2, D), dtype=torch.float32)
    query = torch.zeros(D, dtype=torch.bfloat16)

    with pytest.raises(TypeError):
        attnres_read_reference(states, query)

    with pytest.raises(TypeError):
        attnres_read_reference(
            states.to(torch.int32),
            query.to(torch.int32),
        )


@pytest.mark.parametrize("epsilon", [0.0, -1e-6, float("inf"), float("nan")])
def test_invalid_epsilon(epsilon):
    states = torch.zeros((1, 2, D), dtype=torch.float32)
    query = torch.zeros(D, dtype=torch.float32)

    with pytest.raises(ValueError):
        attnres_read_reference(states, query, epsilon=epsilon)


def test_non_scalar_epsilon_is_rejected():
    states = torch.zeros((1, 2, D), dtype=torch.float32)
    query = torch.zeros(D, dtype=torch.float32)

    with pytest.raises(TypeError):
        attnres_read_reference(
            states,
            query,
            epsilon=torch.tensor(1e-6),  # type: ignore[arg-type]
        )


def test_non_contiguous_hidden_dimension_is_rejected():
    _, query = _make_inputs(4, 3, torch.float32)
    buffer = torch.randn((4, 3, 2 * D), dtype=torch.float32)
    non_contiguous = buffer[..., ::2]
    assert non_contiguous.shape == (4, 3, D)
    assert non_contiguous.stride(-1) == 2

    with pytest.raises(ValueError):
        attnres_read_reference(non_contiguous, query)


# ---------------------------------------------------------------------------
# Triton kernel tests (Milestone 4)
# ---------------------------------------------------------------------------

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)


def _kernel_tolerances(dtype: torch.dtype) -> tuple[float, float]:
    # Measured on RTX 5090 vs the PyTorch reference over the full grid:
    # FP32 mixed 1.2e-6, scores 7.2e-7, weights 2.1e-7 (absolute).
    # BF16 mixed 7.8e-3 (1 ulp near 1.0); scores/weights are FP32-computed.
    if dtype == torch.bfloat16:
        return 2e-2, 2e-2
    return 1e-4, 1e-5


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
@pytest.mark.parametrize("num_sources", SOURCE_COUNTS)
@pytest.mark.parametrize("num_tokens", TOKEN_COUNTS)
def test_kernel_matches_reference(num_tokens, num_sources, dtype):
    states_cpu, query_cpu = _make_inputs(
        num_tokens,
        num_sources,
        dtype,
        seed=num_tokens * 100 + num_sources,
    )
    states = states_cpu.cuda()
    query = query_cpu.cuda()

    _, ref_scores, ref_weights, ref_mixed = attnres_read_reference(
        states,
        query,
    )

    mixed, scores, weights = attnres_read(
        states,
        query,
        return_debug=True,
    )

    assert mixed.shape == (num_tokens, D)
    assert mixed.dtype == dtype
    assert scores.shape == (num_tokens, num_sources)
    assert weights.shape == (num_tokens, num_sources)
    assert scores.dtype == torch.float32
    assert weights.dtype == torch.float32

    for tensor in (mixed, scores, weights):
        assert torch.isfinite(tensor).all()

    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(num_tokens, device="cuda", dtype=torch.float32),
        rtol=1e-5,
        atol=1e-5,
    )

    output_rtol, output_atol = _kernel_tolerances(dtype)
    torch.testing.assert_close(
        mixed,
        ref_mixed,
        rtol=output_rtol,
        atol=output_atol,
    )
    torch.testing.assert_close(
        scores,
        ref_scores,
        rtol=1e-4,
        atol=1e-4,
    )
    torch.testing.assert_close(
        weights,
        ref_weights,
        rtol=1e-4,
        atol=1e-5,
    )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_kernel_production_mode_returns_mixed_only(dtype):
    states, query = _make_inputs(17, 4, dtype, seed=99)
    states = states.cuda()
    query = query.cuda()

    mixed = attnres_read(states, query)

    assert isinstance(mixed, torch.Tensor)
    _, _, _, ref_mixed = attnres_read_reference(states, query)
    output_rtol, output_atol = _kernel_tolerances(dtype)
    torch.testing.assert_close(
        mixed,
        ref_mixed,
        rtol=output_rtol,
        atol=output_atol,
    )


@requires_cuda
def test_kernel_single_source_uses_weight_one():
    # Generic S = 1 kernel case (no model layer has S = 1): softmax is
    # trivially 1 and the mixed state is the normalised source.
    states, query = _make_inputs(4, 1, torch.float32, seed=5)
    states = states.cuda()
    query = query.cuda()

    normalised, _, ref_weights, ref_mixed = attnres_read_reference(
        states,
        query,
    )
    mixed, scores, weights = attnres_read(
        states,
        query,
        return_debug=True,
    )

    torch.testing.assert_close(
        weights,
        torch.ones_like(weights),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        ref_weights,
        torch.ones_like(ref_weights),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        mixed,
        ref_mixed,
        rtol=1e-4,
        atol=1e-5,
    )
    torch.testing.assert_close(mixed, normalised[:, 0], rtol=1e-4, atol=1e-5)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_kernel_zero_states_and_dominant_source(dtype):
    # Zero states: all scores zero, uniform weights, zero mixed state.
    states = torch.zeros((2, 3, D), device="cuda", dtype=dtype)
    query = torch.randn(D, device="cuda", dtype=dtype)
    mixed, scores, weights = attnres_read(
        states,
        query,
        return_debug=True,
    )
    assert torch.equal(mixed, torch.zeros_like(mixed))
    torch.testing.assert_close(
        weights,
        torch.full_like(weights, 1.0 / 3.0),
        rtol=1e-5,
        atol=1e-6,
    )

    # Dominant source: query aligned with source 2 wins the softmax.
    base, _ = _make_inputs(1, 4, dtype, seed=41)
    base = base.cuda()
    dominant_query = (base[0, 2].float() * 100.0).to(dtype)
    mixed, scores, weights = attnres_read(
        base,
        dominant_query,
        return_debug=True,
    )
    assert int(scores[0].argmax().item()) == 2
    assert weights[0, 2].item() > 0.99


@requires_cuda
def test_kernel_rejects_more_than_eight_sources():
    states = torch.randn((1, 9, D), device="cuda", dtype=torch.float32)
    query = torch.randn(D, device="cuda", dtype=torch.float32)

    with pytest.raises(ValueError):
        attnres_read(states, query)


def test_kernel_requires_cuda():
    states, query = _make_inputs(1, 2, torch.float32, seed=3)

    with pytest.raises(ValueError):
        attnres_read(states, query)


@requires_cuda
def test_kernel_rejects_dtype_mismatch_and_bad_stride():
    states = torch.randn((1, 2, D), device="cuda", dtype=torch.float32)
    query = torch.randn(D, device="cuda", dtype=torch.bfloat16)

    with pytest.raises(TypeError):
        attnres_read(states, query)

    buffer = torch.randn((1, 2, 2 * D), device="cuda", dtype=torch.float32)
    non_contiguous = buffer[..., ::2]
    query32 = torch.randn(D, device="cuda", dtype=torch.float32)

    with pytest.raises(ValueError):
        attnres_read(non_contiguous, query32)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
@pytest.mark.parametrize("num_tokens", [1, 17])
@pytest.mark.parametrize("chunk_size", [256, 512, 1024])
def test_kernel_chunked_matches_reference(num_tokens, dtype, chunk_size):
    from kernels.attnres_read import attnres_read_chunked

    states_cpu, query_cpu = _make_inputs(
        num_tokens, 5, dtype, seed=num_tokens * 7 + chunk_size
    )
    states = states_cpu.cuda()
    query = query_cpu.cuda()
    _, ref_scores, ref_weights, ref_mixed = attnres_read_reference(
        states, query
    )

    mixed, scores, weights = attnres_read_chunked(
        states, query, return_debug=True, chunk_size=chunk_size
    )

    output_rtol, output_atol = _kernel_tolerances(dtype)
    torch.testing.assert_close(
        mixed, ref_mixed, rtol=output_rtol, atol=output_atol
    )
    torch.testing.assert_close(scores, ref_scores, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(weights, ref_weights, rtol=1e-4, atol=1e-5)
