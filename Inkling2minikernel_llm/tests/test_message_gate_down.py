"""Tests for the message-gate down-projection kernel (Milestone 8)."""

from __future__ import annotations

import pytest
import torch

from kernels.message_gate_down import (
    grouped_message_gate_down,
    message_gate_down,
)
from loop.contract import CONTRACT
from reference.message_gate_reference import message_gate_reference

D = CONTRACT.hidden_size
R = CONTRACT.gate_rank
DTYPES = (torch.float32, torch.bfloat16)
TOKEN_COUNTS = (1, 4, 17, 128)
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)


def _rand(shape, dtype, seed, scale=1.0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return (
        torch.randn(shape, generator=generator, dtype=torch.float32) * scale
    ).to(dtype).cuda()


def _weights(dtype, seed):
    return _rand((R, 2 * D), dtype, seed, scale=1.0 / (2 * D) ** 0.5)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
@pytest.mark.parametrize("num_tokens", TOKEN_COUNTS)
def test_down_matches_reference_z_and_inverse_rms(num_tokens, dtype):
    x = _rand((num_tokens, D), dtype, seed=num_tokens)
    m = _rand((num_tokens, D), dtype, seed=num_tokens + 100)
    down = _weights(dtype, seed=num_tokens + 200)
    zeros_fg = torch.zeros((D, R), device="cuda", dtype=dtype)

    _, _, ref_z, *_ = message_gate_reference(x, m, down, zeros_fg, zeros_fg)
    z, inv_x, inv_m = message_gate_down(
        x, m, down, return_debug=True
    )

    assert z.shape == (num_tokens, R)
    assert z.dtype == torch.float32
    assert inv_x.shape == (num_tokens,)
    assert inv_m.shape == (num_tokens,)

    torch.testing.assert_close(z, ref_z, rtol=1e-4, atol=1e-5)

    plain_inv_x = torch.rsqrt((x.float() ** 2).mean(-1) + 1e-6)
    plain_inv_m = torch.rsqrt((m.float() ** 2).mean(-1) + 1e-6)
    torch.testing.assert_close(inv_x, plain_inv_x, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(inv_m, plain_inv_m, rtol=1e-5, atol=1e-6)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_down_zero_inputs(dtype):
    x = torch.zeros((4, D), device="cuda", dtype=dtype)
    m = _rand((4, D), dtype, seed=301)
    down = _weights(dtype, seed=302)

    z, inv_x, inv_m = message_gate_down(x, m, down, return_debug=True)

    assert torch.isfinite(z).all()
    # Zero input: inverse RMS is rsqrt(eps), finite and large.
    torch.testing.assert_close(
        inv_x,
        torch.full_like(inv_x, 1000.0),
        rtol=1e-3,
        atol=1e-3,
    )
    _, _, ref_z, *_ = message_gate_reference(
        x, m, down, down.new_zeros((D, R)), down.new_zeros((D, R))
    )
    torch.testing.assert_close(z, ref_z, rtol=1e-4, atol=1e-5)


@requires_cuda
def test_down_grouped_matches_single():
    dtype = torch.bfloat16
    num_tokens = 17
    x = _rand((num_tokens, D), dtype, seed=401)
    messages = torch.stack(
        [_rand((num_tokens, D), dtype, seed=410 + s) for s in range(3)],
        dim=1,
    )
    down_weights = torch.stack(
        [_weights(dtype, seed=420 + s) for s in range(3)]
    ).contiguous()

    grouped_z, grouped_inv_x, grouped_inv_m = grouped_message_gate_down(
        x, messages, down_weights, return_debug=True
    )
    assert grouped_z.shape == (num_tokens, 3, R)
    assert grouped_inv_x.shape == (num_tokens, 3)

    for stream in range(3):
        single_z, single_inv_x, single_inv_m = message_gate_down(
            x,
            messages[:, stream],
            down_weights[stream],
            return_debug=True,
        )
        torch.testing.assert_close(
            grouped_z[:, stream], single_z, rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(
            grouped_inv_x[:, stream], single_inv_x, rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(
            grouped_inv_m[:, stream], single_inv_m, rtol=1e-5, atol=1e-6
        )


def test_down_requires_cuda():
    x = torch.randn((1, D))
    m = torch.randn((1, D))
    down = torch.randn((R, 2 * D))
    with pytest.raises(ValueError):
        message_gate_down(x, m, down)


@requires_cuda
def test_down_rejects_invalid_inputs():
    dtype = torch.float32
    x = _rand((4, D), dtype, seed=501)
    m = _rand((4, D), dtype, seed=502)
    down = _weights(dtype, seed=503)

    with pytest.raises(ValueError):
        message_gate_down(x, m[:3], down)
    with pytest.raises(ValueError):
        message_gate_down(x, m, down[:, :-1])
    with pytest.raises(TypeError):
        message_gate_down(x, m.to(torch.bfloat16), down)
    with pytest.raises(ValueError):
        message_gate_down(x, m, down, epsilon=0.0)
