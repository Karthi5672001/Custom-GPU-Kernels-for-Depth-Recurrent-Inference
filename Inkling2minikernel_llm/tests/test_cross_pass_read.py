"""Tests for the fused four-way Triton cross-pass reader (Milestone 6).

The kernel is compared against the independent Milestone 5 PyTorch
reference across the same grid and edge cases.  B2/B3 statistics are
checked directly: the implied inverse-RMS recovered from a kernel score
and the raw dot product must match the plainly computed inverse-RMS.
"""

from __future__ import annotations

import math

import pytest
import torch

from kernels.cross_pass_read import cross_pass_read
from loop.contract import CONTRACT, CrossPassStream
from reference.cross_pass_read_reference import (
    cross_pass_read_reference,
)

D = CONTRACT.hidden_size
DTYPES = (torch.float32, torch.bfloat16)
TOKEN_COUNTS = (1, 4, 17, 128)
NUM_STREAMS = 4
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)


def _random(shape, dtype, seed, device="cpu"):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(
        shape,
        generator=generator,
        dtype=torch.float32,
    ).to(dtype).to(device)


def _output_tolerances(dtype):
    if dtype == torch.bfloat16:
        # Measured max BF16 message error 7.8e-3 (1 ULP near 1.0).
        return 2e-2, 2e-2
    # Measured max FP32 message error ~1.1e-6.
    return 1e-5, 1e-5


def _check_against_reference(b2, b3, queries):
    _, ref_scores, ref_weights, ref_messages = cross_pass_read_reference(
        b2,
        b3,
        queries,
    )
    messages, scores, weights = cross_pass_read(
        b2,
        b3,
        queries,
        return_debug=True,
    )

    rtol, atol = _output_tolerances(b2.dtype)
    torch.testing.assert_close(
        messages, ref_messages, rtol=rtol, atol=atol
    )
    torch.testing.assert_close(scores, ref_scores, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(weights, ref_weights, rtol=1e-4, atol=1e-6)
    return messages, scores, weights


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
@pytest.mark.parametrize("num_tokens", TOKEN_COUNTS)
def test_kernel_matches_reference(num_tokens, dtype):
    b2 = _random((num_tokens, D), dtype, seed=num_tokens, device="cuda")
    b3 = _random(
        (num_tokens, D), dtype, seed=num_tokens + 100, device="cuda"
    )
    queries = _random(
        (NUM_STREAMS, D), dtype, seed=num_tokens + 200, device="cuda"
    )

    messages, scores, weights = _check_against_reference(b2, b3, queries)

    assert messages.shape == (num_tokens, NUM_STREAMS, D)
    assert scores.shape == (num_tokens, NUM_STREAMS, 2)
    assert weights.shape == (num_tokens, NUM_STREAMS, 2)
    assert messages.dtype == dtype
    assert scores.dtype == torch.float32
    assert weights.dtype == torch.float32

    for tensor in (messages, scores, weights):
        assert torch.isfinite(tensor).all()

    torch.testing.assert_close(
        weights.sum(dim=-1),
        torch.ones(
            num_tokens, NUM_STREAMS, device="cuda", dtype=torch.float32
        ),
        rtol=1e-5,
        atol=1e-5,
    )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_kernel_b2_b3_statistics_match_plain_inverse_rms(dtype):
    num_tokens = 17
    b2 = _random((num_tokens, D), dtype, seed=301, device="cuda")
    b3 = _random((num_tokens, D), dtype, seed=302, device="cuda")
    queries = _random(
        (NUM_STREAMS, D), dtype, seed=303, device="cuda"
    )

    _, scores, _ = _check_against_reference(b2, b3, queries)

    # Implied inverse-RMS: score = inv_rms * (x . q) / sqrt(D) for the raw
    # (unnormalised) dot product.  Compare against the plain statistic.
    for source_tensor, source_idx in ((b2, 0), (b3, 1)):
        plain_inv_rms = torch.rsqrt(
            torch.mean(source_tensor.float() ** 2, dim=-1) + 1e-6
        )
        raw_dots = torch.einsum(
            "td,sd->ts",
            source_tensor.float(),
            queries.float(),
        )
        implied_inv_rms = (
            scores[:, :, source_idx] * math.sqrt(D) / raw_dots
        )
        torch.testing.assert_close(
            implied_inv_rms,
            plain_inv_rms.unsqueeze(1).expand_as(implied_inv_rms),
            rtol=1e-4,
            atol=1e-5,
        )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_kernel_production_mode_returns_messages_only(dtype):
    b2 = _random((4, D), dtype, seed=401, device="cuda")
    b3 = _random((4, D), dtype, seed=402, device="cuda")
    queries = _random((NUM_STREAMS, D), dtype, seed=403, device="cuda")

    messages = cross_pass_read(b2, b3, queries)

    assert isinstance(messages, torch.Tensor)
    _, _, _, ref_messages = cross_pass_read_reference(b2, b3, queries)
    rtol, atol = _output_tolerances(dtype)
    torch.testing.assert_close(
        messages, ref_messages, rtol=rtol, atol=atol
    )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
@pytest.mark.parametrize(
    "case",
    ["identical", "zero_b2", "zero_b3", "both_zero"],
)
def test_kernel_edge_source_cases(dtype, case):
    num_tokens = 17
    base_a = _random((num_tokens, D), dtype, seed=501, device="cuda")
    base_b = _random((num_tokens, D), dtype, seed=502, device="cuda")
    queries = _random(
        (NUM_STREAMS, D), dtype, seed=503, device="cuda"
    )

    if case == "identical":
        b2, b3 = base_a, base_a.clone()
    elif case == "zero_b2":
        b2 = torch.zeros_like(base_a)
        b3 = base_b
    elif case == "zero_b3":
        b2, b3 = base_a, torch.zeros_like(base_b)
    else:
        b2 = torch.zeros_like(base_a)
        b3 = torch.zeros_like(base_b)

    messages, scores, weights = _check_against_reference(b2, b3, queries)
    assert torch.isfinite(messages).all()
    assert torch.isfinite(scores).all()
    assert torch.isfinite(weights).all()

    if case == "both_zero":
        assert torch.equal(messages, torch.zeros_like(messages))
        torch.testing.assert_close(
            weights,
            torch.full_like(weights, 0.5),
            rtol=0.0,
            atol=0.0,
        )


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_kernel_identical_queries(dtype):
    num_tokens = 17
    b2 = _random((num_tokens, D), dtype, seed=601, device="cuda")
    b3 = _random((num_tokens, D), dtype, seed=602, device="cuda")
    single = _random((1, D), dtype, seed=603, device="cuda")
    queries = single.repeat(NUM_STREAMS, 1).contiguous()

    messages, scores, weights = _check_against_reference(b2, b3, queries)

    for stream in range(1, NUM_STREAMS):
        torch.testing.assert_close(
            scores[:, stream],
            scores[:, 0],
            rtol=1e-4,
            atol=1e-5,
        )
        rtol, atol = _output_tolerances(dtype)
        torch.testing.assert_close(
            messages[:, stream],
            messages[:, 0],
            rtol=rtol,
            atol=atol,
        )


@requires_cuda
@pytest.mark.parametrize("favoured_source", [0, 1], ids=["B2", "B3"])
def test_kernel_query_strongly_favouring_source(favoured_source):
    dtype = torch.float32
    b2 = _random((1, D), dtype, seed=701, device="cuda")
    b3 = _random((1, D), dtype, seed=702, device="cuda")

    sources = [b2, b3]
    target = sources[favoured_source][0]
    normalised_target = target * torch.rsqrt(
        torch.mean(target * target) + 1e-6
    )

    queries = torch.zeros((NUM_STREAMS, D), device="cuda", dtype=dtype)
    queries[CrossPassStream.Q] = normalised_target * 10.0

    _, scores, weights = _check_against_reference(b2, b3, queries)
    assert weights[0, CrossPassStream.Q, favoured_source].item() > 0.999


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_kernel_extreme_score_difference(dtype):
    b2 = _random((1, D), dtype, seed=801, device="cuda")
    b3 = _random((1, D), dtype, seed=802, device="cuda")

    target = b2[0].float()
    normalised_target = target * torch.rsqrt(
        torch.mean(target * target) + 1e-6
    )
    queries = torch.zeros((NUM_STREAMS, D), device="cuda", dtype=dtype)
    queries[CrossPassStream.Q] = (normalised_target * 1000.0).to(dtype)

    messages, scores, weights = _check_against_reference(b2, b3, queries)

    for tensor in (messages, scores, weights):
        assert torch.isfinite(tensor).all()
    assert weights[0, CrossPassStream.Q, 0].item() > 0.999999
    assert weights[0, CrossPassStream.Q, 1].item() < 1e-6


def test_kernel_requires_cuda():
    b2 = _random((1, D), torch.float32, seed=901)
    b3 = _random((1, D), torch.float32, seed=902)
    queries = _random((NUM_STREAMS, D), torch.float32, seed=903)

    with pytest.raises(ValueError):
        cross_pass_read(b2, b3, queries)


@requires_cuda
def test_kernel_rejects_invalid_inputs():
    dtype = torch.float32
    b2 = _random((4, D), dtype, seed=1001, device="cuda")
    b3 = _random((4, D), dtype, seed=1002, device="cuda")
    queries = _random((NUM_STREAMS, D), dtype, seed=1003, device="cuda")

    with pytest.raises(ValueError):
        cross_pass_read(b2, b3[:3], queries)

    with pytest.raises(ValueError):
        cross_pass_read(b2, b3, queries[:3])

    with pytest.raises(TypeError):
        cross_pass_read(b2, b3.to(torch.bfloat16), queries)

    with pytest.raises(TypeError):
        cross_pass_read(b2, b3, queries.to(torch.bfloat16))

    with pytest.raises(ValueError):
        cross_pass_read(b2, b3, queries, epsilon=0.0)

    buffer = _random((4, 2 * D), dtype, seed=1004, device="cuda")
    with pytest.raises(ValueError):
        cross_pass_read(buffer[:, ::2], b3, queries)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
@pytest.mark.parametrize("num_tokens", [1, 17])
@pytest.mark.parametrize("chunk_size", [256, 512])
def test_kernel_chunked_matches_reference(num_tokens, dtype, chunk_size):
    from kernels.cross_pass_read import cross_pass_read_chunked

    b2 = _random((num_tokens, D), dtype, seed=2001, device="cuda")
    b3 = _random((num_tokens, D), dtype, seed=2002, device="cuda")
    queries = _random((NUM_STREAMS, D), dtype, seed=2003, device="cuda")

    _, ref_scores, ref_weights, ref_messages = cross_pass_read_reference(
        b2, b3, queries
    )
    messages, scores, weights = cross_pass_read_chunked(
        b2, b3, queries, return_debug=True, chunk_size=chunk_size
    )

    rtol, atol = _output_tolerances(dtype)
    torch.testing.assert_close(messages, ref_messages, rtol=rtol, atol=atol)
    torch.testing.assert_close(scores, ref_scores, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(weights, ref_weights, rtol=1e-4, atol=1e-5)
