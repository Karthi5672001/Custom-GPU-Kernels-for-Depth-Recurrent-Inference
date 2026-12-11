"""Tests for the loop-aware QKV projection (Milestone 12).

The packed output is also fed into the preserved, validated baseline
``packed_qkv_postprocess`` kernel and compared against a plain manual
post-processing expression (the baseline's own ``reference_qkv`` helper
cannot be used: it calls ``clip_qk`` with a missing argument in the
current baseline — noted, not fixed, to preserve the baseline).
"""

from __future__ import annotations

import pytest
import torch

from kernels.loop_qkv_projection import (
    loop_qkv_projection,
    loop_qkv_projection_reference,
)
from loop.contract import CONTRACT

D = CONTRACT.hidden_size
Q_WIDTH = CONTRACT.q_width
K_WIDTH = CONTRACT.k_width
V_WIDTH = CONTRACT.v_width
PACKED_WIDTH = CONTRACT.packed_qkv_width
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
    streams = torch.stack(
        [_rand((num_tokens, D), dtype, seed=seed + s) for s in range(3)],
        dim=1,
    ).contiguous()
    inv = torch.rsqrt((streams.float() ** 2).mean(dim=-1) + 1e-6)
    inv = inv.contiguous()
    norm_weights = [
        (_rand((D,), dtype, seed=seed + 10 + s) * 0.1 + 1.0)
        for s in range(3)
    ]
    weights = [
        _rand((D, Q_WIDTH), dtype, seed=seed + 20, scale=1.0 / D**0.5),
        _rand((D, K_WIDTH), dtype, seed=seed + 21, scale=1.0 / D**0.5),
        _rand((D, V_WIDTH), dtype, seed=seed + 22, scale=1.0 / D**0.5),
    ]
    return streams, inv, norm_weights, weights


def _run_case(streams, inv, norm_weights, weights):
    return loop_qkv_projection(
        streams[:, 0],
        streams[:, 1],
        streams[:, 2],
        inv[:, 0],
        inv[:, 1],
        inv[:, 2],
        norm_weights[0],
        norm_weights[1],
        norm_weights[2],
        weights[0],
        weights[1],
        weights[2],
    )


def _run_reference(streams, inv, norm_weights, weights):
    return loop_qkv_projection_reference(
        streams[:, 0],
        streams[:, 1],
        streams[:, 2],
        inv[:, 0],
        inv[:, 1],
        inv[:, 2],
        norm_weights[0],
        norm_weights[1],
        norm_weights[2],
        weights[0],
        weights[1],
        weights[2],
    )


def _tolerances(dtype):
    # FP32 goes through tl.dot (TF32 accumulation on this path, identical
    # to the validated baseline kernel: measured max err vs FP32 plain
    # 3.7e-6..3.7e-3 scale-relative).  BF16 is 1-ULP scale.
    if dtype == torch.bfloat16:
        return 2e-2, 2e-2
    return 1e-2, 1e-2


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
@pytest.mark.parametrize("num_tokens", [1, 17, 128])
def test_loop_qkv_matches_reference(num_tokens, dtype):
    streams, inv, norm_weights, weights = _case(
        num_tokens, dtype, seed=100
    )

    packed = _run_case(streams, inv, norm_weights, weights)
    reference = _run_reference(streams, inv, norm_weights, weights)

    assert packed.shape == (num_tokens, PACKED_WIDTH)
    assert packed.dtype == dtype
    assert torch.isfinite(packed).all()

    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(packed, reference, rtol=rtol, atol=atol)


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_packed_boundaries_match_per_stream_projections(dtype):
    num_tokens = 17
    streams, inv, norm_weights, weights = _case(
        num_tokens, dtype, seed=200
    )

    packed = _run_case(streams, inv, norm_weights, weights)

    slices = [
        packed[:, :Q_WIDTH],
        packed[:, Q_WIDTH : Q_WIDTH + K_WIDTH],
        packed[:, Q_WIDTH + K_WIDTH :],
    ]
    assert [s.shape[1] for s in slices] == [Q_WIDTH, K_WIDTH, V_WIDTH]

    rtol, atol = _tolerances(dtype)
    for stream_idx, width in enumerate((Q_WIDTH, K_WIDTH, V_WIDTH)):
        normalised = (
            streams[:, stream_idx].float()
            * norm_weights[stream_idx].float()[None, :]
            * inv[:, stream_idx][:, None]
        )
        expected = (normalised @ weights[stream_idx].float()).to(dtype)
        torch.testing.assert_close(
            slices[stream_idx], expected, rtol=rtol, atol=atol
        )


@requires_cuda
def test_zero_stream_stays_zero_in_its_slice():
    dtype = torch.float32
    streams, inv, norm_weights, weights = _case(4, dtype, seed=300)
    streams = streams.clone()
    streams[:, 1] = 0.0

    packed = _run_case(streams, inv, norm_weights, weights)

    k_slice = packed[:, Q_WIDTH : Q_WIDTH + K_WIDTH]
    assert torch.equal(k_slice, torch.zeros_like(k_slice))
    assert packed[:, :Q_WIDTH].abs().max().item() > 0
    assert packed[:, Q_WIDTH + K_WIDTH :].abs().max().item() > 0


@requires_cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d))
def test_packed_output_feeds_validated_baseline_postprocess(dtype):
    baseline_postprocess = pytest.importorskip(
        "fused_kernel.kernels.qkv_postprocess"
    )
    from fused_kernel.kernels.qk_clip import INKLING_QK_CLIP_THRESHOLD
    from fused_kernel.kernels.qkv_projection import INKLING_2_MINI_LAYOUT

    num_tokens = 17
    streams, inv, norm_weights, weights = _case(
        num_tokens, dtype, seed=400
    )
    packed = _run_case(streams, inv, norm_weights, weights)
    assert packed.shape[1] == INKLING_2_MINI_LAYOUT.packed_width

    v_weight = (_rand((128,), dtype, seed=401) * 0.1 + 1.0).contiguous()
    q_out, k_out, v_out = baseline_postprocess.packed_qkv_postprocess(
        packed,
        INKLING_2_MINI_LAYOUT,
        v_weight,
        INKLING_QK_CLIP_THRESHOLD,
    )

    # Manual plain post-processing on the same packed tensor.
    def clip(t):
        norms = torch.sqrt((t * t).sum(dim=-1, keepdim=True))
        scale = torch.clamp(
            INKLING_QK_CLIP_THRESHOLD / norms.clamp_min(1e-6), max=1.0
        )
        return t * scale

    q_plain = clip(
        packed[:, :Q_WIDTH].view(num_tokens, 24, 128).float()
    ).to(dtype)
    k_plain = clip(
        packed[:, Q_WIDTH : Q_WIDTH + K_WIDTH]
        .view(num_tokens, 8, 128)
        .float()
    ).to(dtype)
    v_float = packed[:, Q_WIDTH + K_WIDTH :].view(
        num_tokens, 8, 128
    ).float()
    v_plain = (
        v_float
        * torch.rsqrt((v_float * v_float).mean(dim=-1, keepdim=True) + 1e-6)
        * v_weight.float()
    ).to(dtype)

    assert q_out.shape == (num_tokens, 24, 128)
    assert k_out.shape == (num_tokens, 8, 128)
    assert v_out.shape == (num_tokens, 8, 128)

    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(q_out, q_plain, rtol=rtol, atol=atol)
    torch.testing.assert_close(k_out, k_plain, rtol=rtol, atol=atol)
    torch.testing.assert_close(v_out, v_plain, rtol=rtol, atol=atol)


def test_loop_qkv_requires_cuda():
    dtype = torch.float32
    streams = torch.randn((1, 3, D))
    inv = torch.ones((1, 3))
    norm_weights = [torch.ones((D,)) for _ in range(3)]
    weights = [
        torch.randn((D, Q_WIDTH)),
        torch.randn((D, K_WIDTH)),
        torch.randn((D, V_WIDTH)),
    ]
    with pytest.raises(ValueError):
        _run_case(streams, inv, norm_weights, weights)


@requires_cuda
def test_loop_qkv_rejects_invalid_inputs():
    dtype = torch.float32
    streams, inv, norm_weights, weights = _case(4, dtype, seed=500)

    bad_weights = [weights[0], weights[1][:, :-1], weights[2]]
    with pytest.raises(ValueError):
        _run_case(streams, inv, norm_weights, bad_weights)

    with pytest.raises(TypeError):
        _run_case(
            streams,
            inv.to(torch.bfloat16),
            norm_weights,
            weights,
        )

    with pytest.raises(ValueError):
        _run_case(
            streams,
            inv,
            [norm_weights[0][:-1], norm_weights[1], norm_weights[2]],
            weights,
        )
