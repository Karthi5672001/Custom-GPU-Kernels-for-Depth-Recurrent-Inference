"""Tests for post-gate Q/K/V inverse-RMS statistics (Milestone 11)."""

from __future__ import annotations

import pytest
import torch

from kernels.qkv_stream_inverse_rms import (
    qkv_stream_inverse_rms,
    qkv_stream_norm_apply,
)
from loop.contract import CONTRACT

D = CONTRACT.hidden_size
DTYPES = (torch.float32, torch.bfloat16)
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)


def _rand(shape, dtype, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(
        shape, generator=generator, dtype=torch.float32
    ).to(dtype).cuda()


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
@pytest.mark.parametrize("num_tokens", [1, 4, 17, 128])
def test_stream_inverse_rms_matches_plain(num_tokens, dtype):
    streams = _rand((num_tokens, 3, D), dtype, seed=num_tokens)

    output = qkv_stream_inverse_rms(streams)

    assert output.shape == (num_tokens, 3)
    assert output.dtype == torch.float32

    expected = torch.rsqrt(
        (streams.float() ** 2).mean(dim=-1) + 1e-6
    )
    torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_stream_inverse_rms_zero_stream(dtype):
    streams = _rand((4, 3, D), dtype, seed=101)
    streams[:, 1] = 0.0

    output = qkv_stream_inverse_rms(streams)

    # Zero stream: rsqrt(0 + eps) = 1000, finite.
    torch.testing.assert_close(
        output[:, 1],
        torch.full_like(output[:, 1], 1000.0),
        rtol=1e-3,
        atol=1e-3,
    )
    assert torch.isfinite(output).all()


@requires_cuda
def test_stream_inverse_rms_streams_are_independent():
    dtype = torch.float32
    streams = _rand((4, 3, D), dtype, seed=201)
    scaled = streams.clone()
    scaled[:, 2] = scaled[:, 2] * 4.0

    base = qkv_stream_inverse_rms(streams)
    after = qkv_stream_inverse_rms(scaled)

    torch.testing.assert_close(after[:, :2], base[:, :2], rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        after[:, 2], base[:, 2] / 4.0, rtol=1e-4, atol=1e-6
    )


def test_stream_inverse_rms_requires_cuda():
    with pytest.raises(ValueError):
        qkv_stream_inverse_rms(torch.randn((1, 3, D)))


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
@pytest.mark.parametrize("num_tokens", [1, 17, 128])
@pytest.mark.parametrize("num_streams", [1, 3])
def test_stream_norm_apply_matches_torch(num_tokens, dtype, num_streams):
    streams = _rand((num_tokens, num_streams, D), dtype, seed=401)
    weights = [
        _rand((D,), dtype, seed=410 + s) * 0.1 + 1.0
        for s in range(num_streams)
    ]

    inverse_rms, normed = qkv_stream_norm_apply(streams, weights)

    expected_inv = torch.rsqrt(
        (streams.float() ** 2).mean(dim=-1) + 1e-6
    )
    expected_normed = (
        streams.float()
        * expected_inv.unsqueeze(-1)
        * torch.stack(weights).float().unsqueeze(0)
    ).to(dtype)
    assert inverse_rms.shape == (num_tokens, num_streams)
    assert normed.shape == streams.shape
    assert normed.dtype == dtype
    torch.testing.assert_close(
        inverse_rms, expected_inv, rtol=1e-5, atol=1e-6
    )
    tol = (
        dict(rtol=1e-5, atol=1e-6)
        if dtype == torch.float32
        else dict(rtol=2e-2, atol=2e-2)
    )
    torch.testing.assert_close(normed, expected_normed, **tol)
    # Inverse RMS agrees with the standalone kernel exactly.
    if num_streams == 3:
        torch.testing.assert_close(
            inverse_rms,
            qkv_stream_inverse_rms(streams),
            rtol=0.0,
            atol=0.0,
        )


@requires_cuda
def test_stream_norm_apply_rejects_bad_weights():
    streams = _rand((2, 3, D), torch.bfloat16, seed=501)
    weights = [_rand((D,), torch.bfloat16, seed=510 + s) for s in range(3)]
    with pytest.raises(ValueError):
        qkv_stream_norm_apply(streams, weights[:2])
    with pytest.raises(ValueError):
        qkv_stream_norm_apply(
            streams, [torch.randn((D - 1,), device="cuda")] * 3
        )


@requires_cuda
def test_stream_inverse_rms_rejects_invalid_inputs():
    dtype = torch.float32
    streams = _rand((4, 3, D), dtype, seed=301)

    with pytest.raises(ValueError):
        qkv_stream_inverse_rms(streams[:, :2])
    with pytest.raises(ValueError):
        qkv_stream_inverse_rms(streams[:, :, :-1].contiguous())
    with pytest.raises(ValueError):
        qkv_stream_inverse_rms(streams, epsilon=0.0)
    with pytest.raises(TypeError):
        qkv_stream_inverse_rms(streams.to(torch.int32))
