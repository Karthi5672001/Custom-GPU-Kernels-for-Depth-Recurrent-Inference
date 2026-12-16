"""Tests for the tensor-core Q8 output-head GEMV."""

from __future__ import annotations

import os

import pytest
import torch

from kernels.q8_head import q8_head_gemv

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA-capable GPU is required"
)
requires_gguf = pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q8_0 GGUF to run",
)


def _synthetic_q8(out_dim, in_dim, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    weight = (
        torch.randn((out_dim, in_dim), generator=g) * 0.05
    ).to(torch.bfloat16)
    blocks = in_dim // 32
    w = weight.float().reshape(out_dim, blocks, 32)
    scales = (w.abs().amax(dim=2) / 127.0).clamp_min(1e-8).to(torch.float16)
    quants = torch.round(w / scales.float()[:, :, None]).clamp(-127, 127).to(torch.int8)
    return scales, quants, weight


def _reference(x, scales, quants):
    w = quants.float() * scales.float()[:, :, None]
    w = w.reshape(scales.shape[0], -1).to(torch.bfloat16)
    return (w @ x.to(torch.bfloat16)[None, :].T).float().squeeze(1)


@requires_cuda
@pytest.mark.parametrize(
    "splits,block_out,block_kb",
    [(1, 128, 8), (4, 128, 8), (4, 64, 4), (8, 128, 4), (2, 128, 4)],
)
def test_matches_bf16_reference(splits, block_out, block_kb):
    scales, quants, _ = _synthetic_q8(1024, 256, seed=1)
    g = torch.Generator(device="cpu").manual_seed(2)
    x = torch.randn(256, generator=g).cuda()
    out = q8_head_gemv(
        x, scales.cuda(), quants.cuda(),
        splits=splits, block_out=block_out, block_kb=block_kb,
    )
    expected = _reference(x.cpu(), scales, quants)
    torch.testing.assert_close(out.cpu(), expected, rtol=2e-2, atol=2e-2)


@requires_cuda
def test_splits_agree_and_partial_indivisible():
    # NUM_BLOCKS=36 with BLOCK_KB=8: 5 iterations, SPLITS=4 -> uneven
    # split lengths (masked tail must not change results).
    scales, quants, _ = _synthetic_q8(512, 1152, seed=3)
    g = torch.Generator(device="cpu").manual_seed(4)
    x = torch.randn(1152, generator=g).cuda()
    base = q8_head_gemv(x, scales.cuda(), quants.cuda(), splits=1)
    for splits in (2, 4, 8):
        out = q8_head_gemv(x, scales.cuda(), quants.cuda(), splits=splits)
        torch.testing.assert_close(out, base, rtol=2e-2, atol=2e-2)


@requires_cuda
def test_deterministic():
    scales, quants, _ = _synthetic_q8(2048, 256, seed=5)
    x = torch.randn(256, device="cuda")
    a = q8_head_gemv(x, scales.cuda(), quants.cuda(), splits=4)
    b = q8_head_gemv(x, scales.cuda(), quants.cuda(), splits=4)
    torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)


@requires_cuda
def test_graph_capturable():
    scales, quants, _ = _synthetic_q8(1024, 256, seed=6)
    x_static = torch.randn(256, device="cuda")
    s_cuda, q_cuda = scales.cuda(), quants.cuda()

    def run():
        return q8_head_gemv(x_static, s_cuda, q_cuda, splits=4)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    expected = run()
    static_out = torch.empty_like(expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out.copy_(run())
    torch.cuda.synchronize()
    x_static.normal_()
    expected2 = run()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_out, expected2, rtol=0.0, atol=0.0)


@requires_cuda
@requires_gguf
def test_real_head_argmax_agrees_with_bf16_head():
    from reference.gguf_loader import GGUFLoader
    from reference.model_reference import InklingModelReference, _rms_norm

    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    port = InklingModelReference(loader, device="cuda", rounding="bf16")
    vocab = port.layout.vocabulary

    # Capture real pre-head final states from a tiny monolithic
    # prefill (monkeypatch the batched head, restore after).
    finals = []
    original = port._logits_from_final_batched

    def capturing(final):
        finals.append(final.detach().clone())
        return original(final)

    port._logits_from_final_batched = capturing
    port.prefill([9707, 1879, 11, 220] * 4)
    port._logits_from_final_batched = original
    states = torch.cat(
        [f.reshape(-1, port.layout.hidden) for f in finals], dim=0
    ).float()

    normed = port._round(
        _rms_norm(
            states,
            port._weight("output_norm.weight"),
            port.layout.norm_eps,
        )
    ).to(torch.bfloat16)
    bf16_head = torch.empty(
        (vocab, port.layout.hidden), device="cuda", dtype=torch.bfloat16
    )
    for start in range(0, vocab, 16384):
        stop = min(start + 16384, vocab)
        bf16_head[start:stop].copy_(
            loader.tensor_outer_slice("output.weight", start, stop).to(
                torch.bfloat16
            )
        )
    ref = (normed @ bf16_head.T).float()

    scales_cpu, quants_cpu = loader.q8_matrix("output.weight", 0, vocab)
    scales, quants = scales_cpu.cuda(), quants_cpu.cuda()
    for row in range(states.shape[0]):
        out = q8_head_gemv(normed[row], scales, quants)
        assert int(out.argmax()) == int(ref[row].argmax())
    out = q8_head_gemv(normed[0], scales, quants)
    max_diff = (out - ref[0]).abs().max().item()
    print(f"real head max |logit diff| = {max_diff:.4f}")
    assert max_diff < 1.0
