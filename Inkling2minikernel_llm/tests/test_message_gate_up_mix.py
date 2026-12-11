"""Tests for the message-gate up-projection + mix kernel (Milestone 9)."""

from __future__ import annotations

import pytest
import torch

from kernels.message_gate_up_mix import (
    grouped_message_gate_up_mix,
    message_gate_up_mix,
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


def _case(num_tokens, dtype, seed):
    x = _rand((num_tokens, D), dtype, seed=seed)
    m = _rand((num_tokens, D), dtype, seed=seed + 1)
    down = _rand((R, 2 * D), dtype, seed=seed + 2, scale=1.0 / (2 * D) ** 0.5)
    forget = _rand((D, R), dtype, seed=seed + 3, scale=1.0 / R**0.5)
    gain = _rand((D, R), dtype, seed=seed + 4, scale=1.0 / R**0.5)
    reference = message_gate_reference(x, m, down, forget, gain)
    return x, m, forget, gain, reference


def _mixed_tolerances(dtype):
    if dtype == torch.bfloat16:
        return 2e-2, 2e-2
    return 1e-4, 1e-5


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
@pytest.mark.parametrize("num_tokens", TOKEN_COUNTS)
def test_up_mix_matches_reference(num_tokens, dtype):
    x, m, forget, gain, reference = _case(num_tokens, dtype, seed=100)
    z = reference[2]

    mixed, forget_raw, gain_raw, kappa, gamma = message_gate_up_mix(
        x, m, z, forget, gain, return_debug=True
    )

    rtol, atol = _mixed_tolerances(dtype)
    torch.testing.assert_close(mixed, reference[7], rtol=rtol, atol=atol)
    torch.testing.assert_close(
        forget_raw, reference[3], rtol=1e-4, atol=1e-5
    )
    torch.testing.assert_close(
        gain_raw, reference[4], rtol=1e-4, atol=1e-5
    )
    torch.testing.assert_close(kappa, reference[5], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(gamma, reference[6], rtol=1e-4, atol=1e-5)

    for tensor in (mixed, forget_raw, gain_raw, kappa, gamma):
        assert torch.isfinite(tensor).all()


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_up_mix_production_returns_mixed_only(dtype):
    x, m, forget, gain, reference = _case(4, dtype, seed=200)
    mixed = message_gate_up_mix(x, m, reference[2], forget, gain)
    assert isinstance(mixed, torch.Tensor)
    rtol, atol = _mixed_tolerances(dtype)
    torch.testing.assert_close(mixed, reference[7], rtol=rtol, atol=atol)


@requires_cuda
def test_up_mix_zero_z_is_identity():
    dtype = torch.float32
    x, m, forget, gain, _ = _case(17, dtype, seed=300)
    z = torch.zeros((17, R), device="cuda", dtype=torch.float32)

    mixed, forget_raw, gain_raw, kappa, gamma = message_gate_up_mix(
        x, m, z, forget, gain, return_debug=True
    )

    assert torch.equal(forget_raw, torch.zeros_like(forget_raw))
    assert torch.equal(gain_raw, torch.zeros_like(gain_raw))
    assert torch.equal(kappa, torch.ones_like(kappa))
    assert torch.equal(gamma, torch.zeros_like(gamma))
    assert torch.equal(mixed, x)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_up_mix_saturating_controllers(dtype):
    x, m, forget, gain, reference = _case(4, dtype, seed=400)
    forget_big = (forget.float() * 100.0).to(dtype)
    gain_big = (gain.float() * 100.0).to(dtype)
    down = _rand((R, 2 * D), dtype, seed=401, scale=1.0 / (2 * D) ** 0.5)
    saturated_reference = message_gate_reference(
        x, m, down, forget_big, gain_big
    )
    z = saturated_reference[2]

    mixed, forget_raw, gain_raw, kappa, gamma = message_gate_up_mix(
        x, m, z, forget_big, gain_big, return_debug=True
    )

    for tensor in (mixed, forget_raw, gain_raw, kappa, gamma):
        assert torch.isfinite(tensor).all()
    assert (forget_raw.abs() > 20.0).any()
    assert (gamma.abs() > 0.999).any()

    rtol, atol = _mixed_tolerances(dtype)
    torch.testing.assert_close(
        mixed, saturated_reference[7], rtol=rtol, atol=atol
    )
    torch.testing.assert_close(
        kappa, saturated_reference[5], rtol=1e-4, atol=1e-5
    )


@requires_cuda
def test_up_mix_grouped_matches_single():
    dtype = torch.bfloat16
    num_tokens = 17
    x = _rand((num_tokens, D), dtype, seed=501)
    messages = torch.stack(
        [_rand((num_tokens, D), dtype, seed=510 + s) for s in range(3)],
        dim=1,
    )
    z = torch.stack(
        [_rand((num_tokens, R), dtype, seed=520 + s) for s in range(3)],
        dim=1,
    ).float()
    forget_weights = torch.stack(
        [
            _rand((D, R), dtype, seed=530 + s, scale=0.02)
            for s in range(3)
        ]
    ).contiguous()
    gain_weights = torch.stack(
        [
            _rand((D, R), dtype, seed=540 + s, scale=0.02)
            for s in range(3)
        ]
    ).contiguous()

    grouped = grouped_message_gate_up_mix(
        x, messages, z, forget_weights, gain_weights
    )
    assert grouped.shape == (num_tokens, 3, D)

    for stream in range(3):
        single = message_gate_up_mix(
            x,
            messages[:, stream],
            z[:, stream],
            forget_weights[stream],
            gain_weights[stream],
        )
        torch.testing.assert_close(
            grouped[:, stream], single, rtol=1e-5, atol=1e-5
        )


def test_up_mix_requires_cuda():
    x = torch.randn((1, D))
    with pytest.raises(ValueError):
        message_gate_up_mix(
            x,
            x,
            torch.randn((1, R)),
            torch.randn((D, R)),
            torch.randn((D, R)),
        )


@requires_cuda
def test_up_mix_rejects_invalid_inputs():
    dtype = torch.float32
    x, m, forget, gain, reference = _case(4, dtype, seed=600)
    z = reference[2]

    with pytest.raises(ValueError):
        message_gate_up_mix(x, m[:3], z, forget, gain)
    with pytest.raises(ValueError):
        message_gate_up_mix(x, m, z[:, :-1], forget, gain)
    with pytest.raises(ValueError):
        message_gate_up_mix(x, m, z, forget.T, gain)
    with pytest.raises(TypeError):
        message_gate_up_mix(x, m.to(torch.bfloat16), z, forget, gain)
