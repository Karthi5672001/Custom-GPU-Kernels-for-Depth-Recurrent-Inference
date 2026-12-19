"""Tests for the fused short-conv kernel (compute + history update)."""

from __future__ import annotations

import math

import pytest
import torch

from kernels.short_conv import short_conv_fused

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA-capable GPU is required",
)


def _rand(shape, seed, scale=1.0, dtype=torch.float32):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randn(shape, generator=g) * scale).to(dtype).cuda()


def _reference(x, hist, taps, dynamic, round_bf16):
    """Manual window semantics mirroring the port's conv definition."""
    width = taps.shape[-1]
    window = torch.cat((hist.float(), x.float()), dim=0)
    count = x.shape[0]
    out = torch.zeros_like(x.float())
    for lag in range(width):
        rows = window[width - 1 - lag : width - 1 - lag + count]
        tap = taps.float()[:, width - 1 - lag].unsqueeze(0)
        if dynamic is not None:
            group = x.shape[1] // dynamic.shape[1]
            tap = tap + dynamic.float()[:, :, lag].repeat_interleave(
                group, dim=1
            )
        out = out + tap * rows
    terms = 2 * width + 1 if dynamic is not None else width + 1
    result = (out + x.float()) / math.sqrt(terms)
    if round_bf16:
        result = result.to(torch.bfloat16).float()
    new_hist = window[-(width - 1) :].clone() if width > 1 else window[:0]
    return result, new_hist


@requires_cuda
@pytest.mark.parametrize("round_bf16", [True, False])
@pytest.mark.parametrize("channels,width", [(2304, 4), (64, 3), (128, 1)])
def test_fused_matches_reference(round_bf16, channels, width):
    x = _rand((37, channels), seed=1)
    hist = _rand((width - 1, channels), seed=2, scale=0.5) if width > 1 \
        else torch.empty((0, channels), device="cuda")
    taps = _rand((channels, width), seed=3, scale=0.3)
    hist_work = hist.clone()
    out = short_conv_fused(x, hist_work, taps, None, round_bf16=round_bf16)
    exp_out, exp_hist = _reference(x, hist, taps, None, round_bf16)
    tol = (2e-2, 2e-2) if round_bf16 else (1e-4, 1e-5)
    torch.testing.assert_close(out, exp_out, rtol=tol[0], atol=tol[1])
    torch.testing.assert_close(hist_work, exp_hist, rtol=0.0, atol=0.0)


@requires_cuda
def test_fused_dynamic_taps_and_chaining():
    channels, width, heads = 1024, 4, 8
    xs = [_rand((19, channels), seed=10 + i) for i in range(2)]
    taps = _rand((channels, width), seed=20, scale=0.3)
    dyns = [_rand((19, heads, width), seed=30 + i, scale=0.2) for i in range(2)]

    hist = _rand((width - 1, channels), seed=40, scale=0.5)
    ref_hist = hist.clone()
    for x, dyn in zip(xs, dyns):
        out = short_conv_fused(x, hist, taps, dyn, round_bf16=True)
        exp_out, ref_hist = _reference(x, ref_hist, taps, dyn, True)
        torch.testing.assert_close(out, exp_out, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(hist, ref_hist, rtol=0.0, atol=0.0)


@requires_cuda
def test_fused_residual_delta_exact():
    # delta_out must equal bf16_round(out + residual) - residual
    # exactly (the MoE tail's rounding point), in the same launch.
    channels, width = 2304, 4
    x = _rand((5, channels), seed=70)
    hist = _rand((width - 1, channels), seed=71, scale=0.5)
    taps = _rand((channels, width), seed=72, scale=0.3)
    residual = _rand((5, channels), seed=73)
    delta = torch.empty_like(residual)
    hist_work = hist.clone()
    out = short_conv_fused(
        x, hist_work, taps, None, round_bf16=True,
        residual=residual, delta_out=delta,
    )
    expected_delta = (
        (out + residual).to(torch.bfloat16).float() - residual
    )
    torch.testing.assert_close(delta, expected_delta, rtol=0.0, atol=0.0)
    # And the conv output/history are unchanged vs the no-residual call.
    hist2 = hist.clone()
    out_plain = short_conv_fused(x, hist2, taps, None, round_bf16=True)
    torch.testing.assert_close(out, out_plain, rtol=0.0, atol=0.0)
    torch.testing.assert_close(hist_work, hist2, rtol=0.0, atol=0.0)


@requires_cuda
def test_fused_single_token_decode_shape():
    channels, width = 2304, 4
    x = _rand((1, channels), seed=50)
    hist = _rand((width - 1, channels), seed=51, scale=0.5)
    taps = _rand((channels, width), seed=52, scale=0.3)
    dyn = _rand((1, 8, width), seed=53, scale=0.2)
    hist_work = hist.clone()
    out = short_conv_fused(x, hist_work, taps, dyn, round_bf16=True)
    exp_out, exp_hist = _reference(x, hist, taps, dyn, True)
    torch.testing.assert_close(out, exp_out, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(hist_work, exp_hist, rtol=0.0, atol=0.0)


@requires_cuda
def test_fused_is_graph_capturable():
    channels, width = 512, 4
    x_static = _rand((8, channels), seed=60)
    hist0 = _rand((width - 1, channels), seed=61, scale=0.5)
    hist_static = hist0.clone()
    taps = _rand((channels, width), seed=62, scale=0.3)

    def run():
        return short_conv_fused(x_static, hist_static, taps, None, True)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            hist_static.copy_(hist0)
            run()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    hist_static.copy_(hist0)
    expected = run()
    exp_hist = hist_static.clone()
    static_out = torch.empty_like(expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out.copy_(run())
    torch.cuda.synchronize()
    hist_static.copy_(hist0)
    x_static.normal_(std=0.5)
    expected2 = run()
    exp_hist2 = hist_static.clone()
    hist_static.copy_(hist0)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_out, expected2, rtol=0.0, atol=0.0)
    torch.testing.assert_close(hist_static, exp_hist2, rtol=0.0, atol=0.0)
    del expected, exp_hist


@requires_cuda
@pytest.mark.parametrize("round_bf16", [False, True])
def test_batched_seq_history_matches_per_sequence(round_bf16):
    """hist_seq_stride: each token owns its history region, exactly."""
    torch.manual_seed(0)
    batch, channels, width = 3, 128, 4
    hist_rows = width - 1
    x = torch.randn(batch, channels, device="cuda")
    taps = torch.randn(channels, width, device="cuda")
    hist_all = torch.randn(batch * hist_rows, channels, device="cuda")

    refs = []
    ref_hists = []
    for b in range(batch):
        hist_ref = hist_all[b * hist_rows:(b + 1) * hist_rows].clone()
        refs.append(
            short_conv_fused(
                x[b:b + 1], hist_ref, taps, round_bf16=round_bf16
            )
        )
        ref_hists.append(hist_ref)

    out = short_conv_fused(
        x, hist_all, taps, round_bf16=round_bf16, hist_seq_stride=hist_rows
    )
    for b in range(batch):
        torch.testing.assert_close(out[b], refs[b][0], rtol=0.0, atol=0.0)
        torch.testing.assert_close(
            hist_all[b * hist_rows:(b + 1) * hist_rows],
            ref_hists[b],
            rtol=0.0,
            atol=0.0,
        )
