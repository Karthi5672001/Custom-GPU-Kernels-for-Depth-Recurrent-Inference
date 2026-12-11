"""Tests for the fused cross-pass + gate-down kernel (Milestone 20)."""

from __future__ import annotations

import pytest
import torch

from kernels.cross_gate_down_fusion import (
    fused_cross_gate_down,
    fused_cross_gate_down_split,
    fused_cross_gate_mixed,
)
from kernels.cross_pass_read import cross_pass_read
from kernels.message_gate import grouped_three_gate_qkv
from kernels.message_gate_down import grouped_message_gate_down
from loop.contract import CONTRACT
from reference.cross_pass_read_reference import cross_pass_read_reference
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


def _case(num_tokens, dtype, seed):
    x = _rand((num_tokens, D), dtype, seed)
    b2 = _rand((num_tokens, D), dtype, seed + 1)
    b3 = _rand((num_tokens, D), dtype, seed + 2)
    queries = _rand((4, D), dtype, seed + 3)
    down_weights = torch.stack(
        [
            _rand((R, 2 * D), dtype, seed + 10 + s, 1.0 / (2 * D) ** 0.5)
            for s in range(3)
        ]
    ).contiguous()
    return x, b2, b3, queries, down_weights


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
@pytest.mark.parametrize("num_tokens", [1, 4, 17, 128])
def test_fused_matches_reference_and_unfused(num_tokens, dtype):
    x, b2, b3, queries, down_weights = _case(num_tokens, dtype, seed=100)

    z, scores, weights, inv_x, inv_m = fused_cross_gate_down(
        x, b2, b3, queries, down_weights, return_debug=True
    )

    assert z.shape == (num_tokens, 3, R)
    assert z.dtype == torch.float32
    assert scores.shape == (num_tokens, 4, 2)
    assert inv_x.shape == (num_tokens,)
    assert inv_m.shape == (num_tokens, 3)

    _, ref_scores, ref_weights, ref_messages = cross_pass_read_reference(
        b2, b3, queries
    )
    torch.testing.assert_close(scores, ref_scores, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(weights, ref_weights, rtol=1e-4, atol=1e-6)

    # z against per-stream reference gate bottlenecks.
    zeros_fg = torch.zeros((D, R), device="cuda", dtype=dtype)
    ref_z = torch.stack(
        [
            message_gate_reference(
                x, ref_messages[:, s], down_weights[s], zeros_fg, zeros_fg
            )[2]
            for s in range(3)
        ],
        dim=1,
    )
    # BF16: reference z comes from BF16-rounded messages while the fused
    # kernel keeps the mixture in FP32 (measured abs diff ~5e-3).
    z_rtol = 1e-2 if dtype == torch.bfloat16 else 1e-3
    z_atol = 1e-2 if dtype == torch.bfloat16 else 1e-4
    torch.testing.assert_close(z, ref_z, rtol=z_rtol, atol=z_atol)

    # z against the unfused grouped down kernel on reference messages.
    unfused_z = grouped_message_gate_down(
        x, ref_messages[:, :3].contiguous(), down_weights
    )
    torch.testing.assert_close(z, unfused_z, rtol=z_rtol, atol=z_atol)

    # Inverse-RMS statistics.
    plain_inv_x = torch.rsqrt((x.float() ** 2).mean(-1) + 1e-6)
    torch.testing.assert_close(inv_x, plain_inv_x, rtol=1e-5, atol=1e-6)
    plain_inv_m = torch.rsqrt(
        (ref_messages[:, :3].float() ** 2).mean(dim=-1) + 1e-6
    )
    inv_atol = 1e-3 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(
        inv_m, plain_inv_m, rtol=1e-4, atol=inv_atol
    )


@requires_cuda
def test_fused_zero_b2_source():
    dtype = torch.float32
    x, b2, b3, queries, down_weights = _case(4, dtype, seed=200)
    b2 = torch.zeros_like(b2)

    z, scores, weights, inv_x, inv_m = fused_cross_gate_down(
        x, b2, b3, queries, down_weights, return_debug=True
    )

    assert torch.isfinite(z).all()
    assert torch.equal(
        scores[:, :, 0], torch.zeros_like(scores[:, :, 0])
    )
    _, ref_scores, _, ref_messages = cross_pass_read_reference(
        b2, b3, queries
    )
    torch.testing.assert_close(scores, ref_scores, rtol=1e-4, atol=1e-6)
    unfused_z = grouped_message_gate_down(
        x, ref_messages[:, :3].contiguous(), down_weights
    )
    torch.testing.assert_close(z, unfused_z, rtol=1e-4, atol=1e-5)


@requires_cuda
def test_fused_large_token_count_correctness():
    # T=384 exercises the num_warps=4 dispatch branch (<=256 uses 8).
    dtype = torch.bfloat16
    x, b2, b3, queries, down_weights = _case(384, dtype, seed=400)

    z = fused_cross_gate_down(x, b2, b3, queries, down_weights)
    _, _, _, ref_messages = cross_pass_read_reference(b2, b3, queries)
    unfused_z = grouped_message_gate_down(
        x, ref_messages[:, :3].contiguous(), down_weights
    )
    torch.testing.assert_close(z, unfused_z, rtol=1e-2, atol=1e-2)


def test_fused_requires_cuda_and_validates():
    dtype = torch.float32
    x = torch.randn((1, D))
    b2 = torch.randn((1, D))
    queries = torch.randn((4, D))
    down_weights = torch.randn((3, R, 2 * D))

    with pytest.raises(ValueError):
        fused_cross_gate_down(x, b2, b2, queries, down_weights)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
@pytest.mark.parametrize("num_tokens", [1, 4, 17, 128, 384])
@pytest.mark.parametrize("rank_blocks", [1, 2, 4])
def test_split_matches_unsplit(num_tokens, dtype, rank_blocks):
    x, b2, b3, queries, down_weights = _case(
        num_tokens, dtype, seed=100 + num_tokens
    )

    split_out = fused_cross_gate_down_split(
        x, b2, b3, queries, down_weights,
        return_debug=True, rank_blocks=rank_blocks,
    )
    z, scores, weights, inv_x, inv_m = fused_cross_gate_down(
        x, b2, b3, queries, down_weights, return_debug=True
    )

    tol = (
        dict(rtol=1e-4, atol=1e-5)
        if dtype == torch.float32
        else dict(rtol=1e-2, atol=1e-2)
    )
    # Pass C reduction order differs by rank slice; Pass A/B identical.
    torch.testing.assert_close(split_out[0], z, **tol)
    torch.testing.assert_close(split_out[1], scores, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(split_out[2], weights, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(split_out[3], inv_x, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(split_out[4], inv_m, rtol=1e-4, atol=1e-6)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
@pytest.mark.parametrize("num_tokens", [1, 4, 128])
def test_fused_mixed_matches_sequence(num_tokens, dtype):
    x, b2, b3, queries, down_weights = _case(
        num_tokens, dtype, seed=700 + num_tokens
    )
    forget = torch.stack(
        [
            _rand((D, R), dtype, seed=720 + s, scale=1.0 / R**0.5)
            for s in range(3)
        ]
    ).contiguous()
    gain = torch.stack(
        [
            _rand((D, R), dtype, seed=740 + s, scale=1.0 / R**0.5)
            for s in range(3)
        ]
    ).contiguous()

    mixed = fused_cross_gate_mixed(
        x, b2, b3, queries, down_weights, forget, gain
    )
    messages = cross_pass_read(b2, b3, queries)[:, :3].contiguous()
    expected = grouped_three_gate_qkv(
        x, messages.contiguous(), down_weights, forget, gain
    )

    assert mixed.shape == (num_tokens, 3, D)
    assert mixed.dtype == dtype
    tol = (
        dict(rtol=1e-4, atol=1e-5)
        if dtype == torch.float32
        else dict(rtol=2e-2, atol=2e-2)
    )
    torch.testing.assert_close(mixed, expected, **tol)


@requires_cuda
def test_split_rejects_bad_rank_blocks():
    x, b2, b3, queries, down_weights = _case(2, torch.float32, seed=600)
    with pytest.raises(ValueError):
        fused_cross_gate_down_split(
            x, b2, b3, queries, down_weights, rank_blocks=3
        )
    with pytest.raises(ValueError):
        fused_cross_gate_down_split(
            x, b2, b3, queries, down_weights, rank_blocks=0
        )


@requires_cuda
def test_fused_rejects_invalid_inputs():
    dtype = torch.float32
    x, b2, b3, queries, down_weights = _case(4, dtype, seed=300)

    with pytest.raises(ValueError):
        fused_cross_gate_down(x, b2, b3[:3], queries, down_weights)
    with pytest.raises(ValueError):
        fused_cross_gate_down(x, b2, b3, queries[:3], down_weights)
    with pytest.raises(ValueError):
        fused_cross_gate_down(x, b2, b3, queries, down_weights[0])
    with pytest.raises(TypeError):
        fused_cross_gate_down(
            x, b2.to(torch.bfloat16), b3, queries, down_weights
        )
