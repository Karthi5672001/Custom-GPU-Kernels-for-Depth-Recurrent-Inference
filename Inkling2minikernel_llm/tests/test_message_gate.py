"""Tests for the composed gate and three-stream Q/K/V paths (Milestone 10)."""

from __future__ import annotations

import pytest
import torch

from kernels.message_gate import (
    grouped_three_gate_qkv,
    message_gate,
    three_gate_qkv,
)
from loop.contract import CONTRACT, CrossPassStream
from reference.message_gate_reference import message_gate_reference

D = CONTRACT.hidden_size
R = CONTRACT.gate_rank
DTYPES = (torch.float32, torch.bfloat16)
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)


def _rand(shape, dtype, seed, scale=1.0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return (
        torch.randn(shape, generator=generator, dtype=torch.float32) * scale
    ).to(dtype).cuda()


def _three_gate_case(num_tokens, dtype, seed):
    x = _rand((num_tokens, D), dtype, seed=seed)
    messages = torch.stack(
        [_rand((num_tokens, D), dtype, seed=seed + 10 + s) for s in range(3)],
        dim=1,
    )
    down = torch.stack(
        [
            _rand((R, 2 * D), dtype, seed=seed + 20 + s, scale=1.0 / (2 * D) ** 0.5)
            for s in range(3)
        ]
    ).contiguous()
    forget = torch.stack(
        [
            _rand((D, R), dtype, seed=seed + 30 + s, scale=1.0 / R**0.5)
            for s in range(3)
        ]
    ).contiguous()
    gain = torch.stack(
        [
            _rand((D, R), dtype, seed=seed + 40 + s, scale=1.0 / R**0.5)
            for s in range(3)
        ]
    ).contiguous()
    return x, messages, down, forget, gain


def _reference_stacked(x, messages, down, forget, gain):
    return torch.stack(
        [
            message_gate_reference(
                x,
                messages[:, s],
                down[s],
                forget[s],
                gain[s],
            )[7]
            for s in range(3)
        ],
        dim=1,
    )


def _tolerances(dtype):
    if dtype == torch.bfloat16:
        return 2e-2, 2e-2
    return 1e-4, 1e-5


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_composed_single_gate_matches_reference(dtype):
    x, messages, down, forget, gain = _three_gate_case(17, dtype, seed=100)
    reference = message_gate_reference(
        x, messages[:, 0], down[0], forget[0], gain[0]
    )

    mixed = message_gate(x, messages[:, 0], down[0], forget[0], gain[0])
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(mixed, reference[7], rtol=rtol, atol=atol)

    debug = message_gate(
        x,
        messages[:, 0],
        down[0],
        forget[0],
        gain[0],
        return_debug=True,
    )
    # Debug tuple follows the Milestone 7 reference order.
    assert len(debug) == 8
    torch.testing.assert_close(debug[2], reference[2], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(debug[5], reference[5], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(debug[7], reference[7], rtol=rtol, atol=atol)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
@pytest.mark.parametrize("num_tokens", [1, 17, 128])
def test_three_gate_independent_matches_reference_stack(num_tokens, dtype):
    x, messages, down, forget, gain = _three_gate_case(
        num_tokens, dtype, seed=200
    )
    reference = _reference_stacked(x, messages, down, forget, gain)

    output = three_gate_qkv(x, messages, down, forget, gain)

    assert output.shape == (num_tokens, 3, D)
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(output, reference, rtol=rtol, atol=atol)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_three_gate_grouped_matches_independent(dtype):
    x, messages, down, forget, gain = _three_gate_case(17, dtype, seed=300)

    independent = three_gate_qkv(x, messages, down, forget, gain)
    grouped = grouped_three_gate_qkv(x, messages, down, forget, gain)

    assert grouped.shape == independent.shape
    if dtype == torch.float32:
        torch.testing.assert_close(
            grouped, independent, rtol=1e-5, atol=1e-6
        )
    else:
        torch.testing.assert_close(
            grouped, independent, rtol=2e-2, atol=2e-2
        )


@requires_cuda
def test_three_gate_stream_permutation():
    # Permuting messages and weights together permutes outputs identically:
    # streams are not cross-wired and the shared current mix is correct.
    dtype = torch.float32
    x, messages, down, forget, gain = _three_gate_case(4, dtype, seed=400)
    perm = [2, 0, 1]  # new order reads old streams [2, 0, 1]

    base = three_gate_qkv(x, messages, down, forget, gain)
    permuted = three_gate_qkv(
        x,
        messages[:, perm],
        down[perm],
        forget[perm],
        gain[perm],
    )

    for new_idx, old_idx in enumerate(perm):
        torch.testing.assert_close(
            permuted[:, new_idx],
            base[:, old_idx],
            rtol=1e-5,
            atol=1e-6,
        )


@requires_cuda
def test_three_gate_stream_order_matches_enum():
    # Q/K/V slots in the stacked tensors follow CrossPassStream order.
    assert [int(s) for s in (CrossPassStream.Q, CrossPassStream.K, CrossPassStream.V)] == [0, 1, 2]
    dtype = torch.float32
    x, messages, down, forget, gain = _three_gate_case(4, dtype, seed=500)

    output = three_gate_qkv(x, messages, down, forget, gain)
    for stream in (CrossPassStream.Q, CrossPassStream.K, CrossPassStream.V):
        expected = message_gate_reference(
            x,
            messages[:, int(stream)],
            down[int(stream)],
            forget[int(stream)],
            gain[int(stream)],
        )[7]
        torch.testing.assert_close(
            output[:, int(stream)], expected, rtol=1e-4, atol=1e-5
        )


@requires_cuda
def test_three_gate_dispatch_modes():
    dtype = torch.bfloat16
    # Small T: auto must match explicit grouped.
    x, messages, down, forget, gain = _three_gate_case(17, dtype, seed=700)
    auto = three_gate_qkv(x, messages, down, forget, gain)
    grouped = three_gate_qkv(
        x, messages, down, forget, gain, dispatch="grouped"
    )
    torch.testing.assert_close(auto, grouped, rtol=2e-2, atol=2e-2)

    # Large T (>256): auto must match explicit independent.
    x_big, messages_big, down_big, forget_big, gain_big = _three_gate_case(
        384, dtype, seed=800
    )
    auto_big = three_gate_qkv(
        x_big, messages_big, down_big, forget_big, gain_big
    )
    independent_big = three_gate_qkv(
        x_big,
        messages_big,
        down_big,
        forget_big,
        gain_big,
        dispatch="independent",
    )
    torch.testing.assert_close(
        auto_big, independent_big, rtol=1e-5, atol=1e-6
    )

    with pytest.raises(ValueError):
        three_gate_qkv(
            x, messages, down, forget, gain, dispatch="bogus"
        )


@requires_cuda
def test_three_gate_rejects_bad_shapes():
    dtype = torch.float32
    x, messages, down, forget, gain = _three_gate_case(4, dtype, seed=600)

    with pytest.raises(ValueError):
        three_gate_qkv(x, messages[:, :2], down, forget, gain)
    with pytest.raises(ValueError):
        grouped_three_gate_qkv(x, messages, down[0], forget, gain)
    with pytest.raises(ValueError):
        three_gate_qkv(x, messages[:2], down, forget, gain)
