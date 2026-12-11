"""Tests for the single message-gate reference (Milestone 7).

Expected values come from a second plain expression using einsum
projections (different reduction order from the implementation's matmuls)
written directly in this file; no implementation helpers are reused.
"""

from __future__ import annotations

import inspect
import math

import pytest
import torch

from loop.contract import CONTRACT
from reference.message_gate_reference import message_gate_reference

D = CONTRACT.hidden_size
R = CONTRACT.gate_rank
DTYPES = (torch.float32, torch.bfloat16)
TOKEN_COUNTS = (1, 4, 17, 128)


def _rand(shape, dtype, seed, scale=1.0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return (
        torch.randn(shape, generator=generator, dtype=torch.float32)
        * scale
    ).to(dtype)


def _weights(dtype, seed):
    down = _rand((R, 2 * D), dtype, seed, scale=1.0 / math.sqrt(2 * D))
    forget = _rand((D, R), dtype, seed + 1, scale=1.0 / math.sqrt(R))
    gain = _rand((D, R), dtype, seed + 2, scale=1.0 / math.sqrt(R))
    return down, forget, gain


def _plain_expected(x, m, down, forget, gain, epsilon=1e-6):
    dtype = x.dtype
    x_norm = x.float() * torch.rsqrt(
        (x.float() * x.float()).mean(dim=-1, keepdim=True) + epsilon
    )
    m_norm = m.float() * torch.rsqrt(
        (m.float() * m.float()).mean(dim=-1, keepdim=True) + epsilon
    )
    joined = torch.cat([x_norm, m_norm], dim=-1)
    z = torch.einsum("td,rd->tr", joined, down.float())
    forget_raw = torch.einsum("tr,dr->td", z, forget.float())
    gain_raw = torch.einsum("tr,dr->td", z, gain.float())
    kappa = 1.0 - torch.tanh(forget_raw)
    gamma = torch.tanh(gain_raw)
    mixed = kappa * x.float() + gamma * m.float()
    return (
        x_norm.to(dtype),
        m_norm.to(dtype),
        z,
        forget_raw,
        gain_raw,
        kappa,
        gamma,
        mixed.to(dtype),
    )


def _assert_close_all(actual, expected, dtype):
    if dtype == torch.bfloat16:
        state_rtol, state_atol = 2e-2, 2e-2
    else:
        state_rtol, state_atol = 1e-4, 1e-5
    # x_norm, m_norm, mixed are input-dtype outputs.
    for index in (0, 1, 7):
        torch.testing.assert_close(
            actual[index], expected[index], rtol=state_rtol, atol=state_atol
        )
    # z, forget_raw, gain_raw, kappa, gamma are FP32 internals.
    for index in (2, 3, 4, 5, 6):
        torch.testing.assert_close(
            actual[index], expected[index], rtol=1e-4, atol=1e-5
        )


def _check(x, m, down, forget, gain):
    actual = message_gate_reference(x, m, down, forget, gain)
    expected = _plain_expected(x, m, down, forget, gain)
    _assert_close_all(actual, expected, x.dtype)
    return actual


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
@pytest.mark.parametrize("num_tokens", TOKEN_COUNTS)
def test_random_real_size_matches_plain_expression(num_tokens, dtype):
    x = _rand((num_tokens, D), dtype, seed=num_tokens)
    m = _rand((num_tokens, D), dtype, seed=num_tokens + 100)
    down, forget, gain = _weights(dtype, seed=num_tokens + 200)

    outputs = _check(x, m, down, forget, gain)
    x_norm, m_norm, z, forget_raw, gain_raw, kappa, gamma, mixed = outputs

    assert x_norm.shape == (num_tokens, D)
    assert m_norm.shape == (num_tokens, D)
    assert z.shape == (num_tokens, R)
    for tensor in (forget_raw, gain_raw, kappa, gamma, mixed):
        assert tensor.shape == (num_tokens, D)

    assert x_norm.dtype == dtype
    assert m_norm.dtype == dtype
    assert mixed.dtype == dtype
    for tensor in (z, forget_raw, gain_raw, kappa, gamma):
        assert tensor.dtype == torch.float32

    for tensor in outputs:
        assert torch.isfinite(tensor).all()

    assert (kappa >= 0.0).all() and (kappa <= 2.0).all()
    assert (gamma >= -1.0).all() and (gamma <= 1.0).all()


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_zero_current_state(dtype):
    num_tokens = 17
    x = torch.zeros((num_tokens, D), dtype=dtype)
    m = _rand((num_tokens, D), dtype, seed=301)
    down, forget, gain = _weights(dtype, seed=302)

    x_norm, m_norm, z, forget_raw, gain_raw, kappa, gamma, mixed = _check(
        x, m, down, forget, gain
    )

    assert torch.equal(x_norm, torch.zeros_like(x_norm))
    # mixed = kappa * 0 + gamma * m
    expected = (gamma * m.float()).to(dtype)
    torch.testing.assert_close(
        mixed,
        expected,
        rtol=_state_tolerances(dtype)[0],
        atol=_state_tolerances(dtype)[1],
    )
    assert torch.isfinite(mixed).all()


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_zero_message(dtype):
    num_tokens = 17
    x = _rand((num_tokens, D), dtype, seed=401)
    m = torch.zeros((num_tokens, D), dtype=dtype)
    down, forget, gain = _weights(dtype, seed=402)

    x_norm, m_norm, z, forget_raw, gain_raw, kappa, gamma, mixed = _check(
        x, m, down, forget, gain
    )

    assert torch.equal(m_norm, torch.zeros_like(m_norm))
    expected = (kappa * x.float()).to(dtype)
    torch.testing.assert_close(
        mixed,
        expected,
        rtol=_state_tolerances(dtype)[0],
        atol=_state_tolerances(dtype)[1],
    )
    assert torch.isfinite(mixed).all()


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_zero_weights_give_identity_mix_proving_no_bias(dtype):
    num_tokens = 17
    x = _rand((num_tokens, D), dtype, seed=501)
    m = _rand((num_tokens, D), dtype, seed=502)
    down = torch.zeros((R, 2 * D), dtype=dtype)
    forget = torch.zeros((D, R), dtype=dtype)
    gain = torch.zeros((D, R), dtype=dtype)

    x_norm, m_norm, z, forget_raw, gain_raw, kappa, gamma, mixed = (
        message_gate_reference(x, m, down, forget, gain)
    )

    assert torch.equal(z, torch.zeros_like(z))
    assert torch.equal(forget_raw, torch.zeros_like(forget_raw))
    assert torch.equal(gain_raw, torch.zeros_like(gain_raw))
    # No bias: tanh(0)=0 so kappa=1, gamma=0 and mixed == x exactly.
    assert torch.equal(kappa, torch.ones_like(kappa))
    assert torch.equal(gamma, torch.zeros_like(gamma))
    assert torch.equal(mixed, x)


def test_signature_has_no_bias_parameters():
    parameters = set(inspect.signature(message_gate_reference).parameters)
    assert parameters == {
        "current_mix",
        "message",
        "down_weight",
        "forget_weight",
        "gain_weight",
        "epsilon",
    }
    assert not any("bias" in name for name in parameters)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_saturating_controller_outputs(dtype):
    num_tokens = 4
    x = _rand((num_tokens, D), dtype, seed=601)
    m = _rand((num_tokens, D), dtype, seed=602)
    down, forget, gain = _weights(dtype, seed=603)
    # Scale controllers so pre-tanh values are deep in saturation.
    forget_big = (forget.float() * 100.0).to(dtype)
    gain_big = (gain.float() * 100.0).to(dtype)

    outputs = message_gate_reference(x, m, down, forget_big, gain_big)
    _, _, _, forget_raw, gain_raw, kappa, gamma, mixed = outputs

    for tensor in outputs:
        assert torch.isfinite(tensor).all()

    # Both saturation directions actually occur at this scale.
    assert (forget_raw > 20.0).any()
    assert (forget_raw < -20.0).any()
    assert (gain_raw > 20.0).any()
    assert (gain_raw < -20.0).any()

    saturated_forget = forget_raw.abs() > 20.0
    expected_kappa = torch.where(
        forget_raw > 0, torch.zeros_like(kappa), torch.full_like(kappa, 2.0)
    )
    torch.testing.assert_close(
        kappa[saturated_forget],
        expected_kappa[saturated_forget],
        rtol=0.0,
        atol=1e-6,
    )

    saturated_gain = gain_raw.abs() > 20.0
    expected_gamma = torch.where(
        gain_raw > 0, torch.ones_like(gamma), -torch.ones_like(gamma)
    )
    torch.testing.assert_close(
        gamma[saturated_gain],
        expected_gamma[saturated_gain],
        rtol=0.0,
        atol=1e-6,
    )


def _state_tolerances(dtype):
    if dtype == torch.bfloat16:
        return 2e-2, 2e-2
    return 1e-4, 1e-5


def test_invalid_shapes():
    dtype = torch.float32
    x = _rand((4, D), dtype, seed=701)
    m = _rand((4, D), dtype, seed=702)
    down, forget, gain = _weights(dtype, seed=703)

    with pytest.raises(ValueError):
        message_gate_reference(x, m[:3], down, forget, gain)

    with pytest.raises(ValueError):
        message_gate_reference(x, m, down[:, :-1], forget, gain)

    with pytest.raises(ValueError):
        message_gate_reference(x, m, down, forget.T, gain)

    with pytest.raises(ValueError):
        message_gate_reference(x, m, down, forget, gain[:, :-1])

    with pytest.raises(ValueError):
        message_gate_reference(x[:, :-1].contiguous(), m, down, forget, gain)

    with pytest.raises(ValueError):
        message_gate_reference(x.unsqueeze(1), m, down, forget, gain)


def test_invalid_dtype_combinations():
    x = _rand((4, D), torch.float32, seed=801)
    m = _rand((4, D), torch.float32, seed=802)
    down, forget, gain = _weights(torch.float32, seed=803)

    with pytest.raises(TypeError):
        message_gate_reference(
            x, m.to(torch.bfloat16), down, forget, gain
        )

    with pytest.raises(TypeError):
        message_gate_reference(
            x, m, down.to(torch.bfloat16), forget, gain
        )

    with pytest.raises(TypeError):
        message_gate_reference(x, m, down, forget, gain.to(torch.int32))


@pytest.mark.parametrize("epsilon", [0.0, -1e-6, float("inf"), float("nan")])
def test_invalid_epsilon(epsilon):
    dtype = torch.float32
    x = _rand((1, D), dtype, seed=901)
    m = _rand((1, D), dtype, seed=902)
    down, forget, gain = _weights(dtype, seed=903)

    with pytest.raises(ValueError):
        message_gate_reference(x, m, down, forget, gain, epsilon=epsilon)


def test_non_contiguous_hidden_dimension_is_rejected():
    dtype = torch.float32
    x = _rand((4, 2 * D), dtype, seed=1001)[:, ::2]
    m = _rand((4, D), dtype, seed=1002)
    down, forget, gain = _weights(dtype, seed=1003)
    assert x.stride(-1) == 2

    with pytest.raises(ValueError):
        message_gate_reference(x, m, down, forget, gain)
