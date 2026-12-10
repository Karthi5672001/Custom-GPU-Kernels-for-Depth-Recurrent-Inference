"""FP16 support and extreme-scale robustness spot tests.

FP16 is an allowed dtype in every wrapper but the main suites exercise
FP32/BF16 (the development path).  These spot tests confirm the kernels
run correctly in FP16 and stay finite under extreme input scaling.
"""

from __future__ import annotations

import pytest
import torch

from kernels.attnres_read import attnres_read
from kernels.cross_pass_read import cross_pass_read
from kernels.message_gate import message_gate
from loop.contract import CONTRACT
from reference.attnres_read_reference import attnres_read_reference
from reference.cross_pass_read_reference import cross_pass_read_reference
from reference.message_gate_reference import message_gate_reference

D = CONTRACT.hidden_size
R = CONTRACT.gate_rank
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)


def _rand(shape, dtype, seed, scale=1.0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return (
        torch.randn(shape, generator=generator, dtype=torch.float32) * scale
    ).to(dtype).cuda()


@requires_cuda
def test_attnres_kernel_fp16():
    states = _rand((17, 4, D), torch.float16, seed=1)
    query = _rand((D,), torch.float16, seed=2)
    _, ref_scores, ref_weights, ref_mixed = attnres_read_reference(
        states, query
    )
    mixed, scores, weights = attnres_read(
        states, query, return_debug=True
    )
    torch.testing.assert_close(mixed, ref_mixed, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(scores, ref_scores, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(weights, ref_weights, rtol=1e-3, atol=1e-5)


@requires_cuda
def test_cross_pass_kernel_fp16():
    b2 = _rand((17, D), torch.float16, seed=3)
    b3 = _rand((17, D), torch.float16, seed=4)
    queries = _rand((4, D), torch.float16, seed=5)
    _, ref_scores, ref_weights, ref_messages = (
        cross_pass_read_reference(b2, b3, queries)
    )
    messages, scores, weights = cross_pass_read(
        b2, b3, queries, return_debug=True
    )
    torch.testing.assert_close(
        messages, ref_messages, rtol=2e-2, atol=2e-2
    )
    torch.testing.assert_close(scores, ref_scores, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(weights, ref_weights, rtol=1e-3, atol=1e-5)


@requires_cuda
def test_composed_gate_fp16():
    dtype = torch.float16
    x = _rand((17, D), dtype, seed=6)
    m = _rand((17, D), dtype, seed=7)
    down = _rand((R, 2 * D), dtype, seed=8, scale=1.0 / (2 * D) ** 0.5)
    forget = _rand((D, R), dtype, seed=9, scale=1.0 / R**0.5)
    gain = _rand((D, R), dtype, seed=10, scale=1.0 / R**0.5)
    reference = message_gate_reference(x, m, down, forget, gain)
    mixed = message_gate(x, m, down, forget, gain)
    torch.testing.assert_close(
        mixed, reference[7], rtol=2e-2, atol=2e-2
    )
    assert torch.isfinite(mixed).all()


@requires_cuda
@pytest.mark.parametrize("scale", [1e4, 1e-4])
def test_attnres_extreme_scaling_finite_and_matches(scale):
    dtype = torch.bfloat16
    states = _rand((4, 3, D), dtype, seed=11) * scale
    query = _rand((D,), dtype, seed=12)
    _, _, _, ref_mixed = attnres_read_reference(states, query)
    mixed = attnres_read(states, query)
    assert torch.isfinite(mixed).all()
    assert torch.isfinite(ref_mixed).all()
    torch.testing.assert_close(mixed, ref_mixed, rtol=2e-2, atol=2e-2)


@requires_cuda
def test_cross_pass_extreme_scaling_finite_and_matches():
    dtype = torch.bfloat16
    b2 = _rand((4, D), dtype, seed=13) * 1000.0
    b3 = _rand((4, D), dtype, seed=14) * 0.001
    queries = _rand((4, D), dtype, seed=15)
    _, _, _, ref_messages = cross_pass_read_reference(b2, b3, queries)
    messages = cross_pass_read(b2, b3, queries)
    assert torch.isfinite(messages).all()
    torch.testing.assert_close(
        messages, ref_messages, rtol=2e-2, atol=2e-2
    )
