"""Tests for the Q4_K grouped expert GEMV (decode) and GEMM (prefill)."""

from __future__ import annotations

import os

import pytest
import torch

from kernels.q4k_grouped_gemm import (
    q4k_grouped_expert_gemm_capturable,
    q4k_grouped_expert_gemm_capturable_weighted_sum,
    q4k_grouped_expert_gemm_static,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA-capable GPU is required"
)


def _rand_blocks(experts, out, in_dim, seed):
    g = torch.Generator().manual_seed(seed)
    blocks = in_dim // 256
    qs = torch.randint(
        0, 256, (experts, out, blocks, 128), dtype=torch.uint8, generator=g
    )
    sc = torch.randint(
        0, 64, (experts, out, blocks, 8), dtype=torch.uint8, generator=g
    )
    mn = torch.randint(
        0, 64, (experts, out, blocks, 8), dtype=torch.uint8, generator=g
    )
    d = (torch.rand(experts, out, blocks, generator=g) * 0.01 + 0.001).half()
    dmin = (torch.rand(experts, out, blocks, generator=g) * 0.01).half()
    return qs, sc, mn, d, dmin


def _dequant_reference(qs, sc, mn, d, dmin):
    """[out, in] FP32 weights from one expert's split Q4_K blocks."""
    out, blocks, _ = qs.shape
    lo = (qs & 0x0F).to(torch.float32).reshape(out, blocks, 4, 32)
    hi = (qs >> 4).to(torch.float32).reshape(out, blocks, 4, 32)
    stacked = torch.stack([lo, hi], dim=3)  # [out, blocks, 4, 2, 32]
    values = stacked.reshape(out, blocks, 8, 32)
    s = d.float()[:, :, None] * sc.float()
    m = dmin.float()[:, :, None] * mn.float()
    weights = values * s[:, :, :, None] - m[:, :, :, None]
    return weights.reshape(out, -1)


@requires_cuda
def test_grouped_gemv_matches_dequant_reference():
    experts, out, in_dim = 3, 64, 512
    qs, sc, mn, d, dmin = _rand_blocks(experts, out, in_dim, seed=0)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, in_dim, generator=g).to("cuda")
    ids = torch.tensor([[0, 2, 1, 2], [1, 1, 0, 2]], dtype=torch.int32).to(
        "cuda"
    )

    got = q4k_grouped_expert_gemm_static(
        x,
        ids,
        qs.cuda(),
        sc.cuda(),
        mn.cuda(),
        d.cuda(),
        dmin.cuda(),
    )

    weights = [
        _dequant_reference(qs[e], sc[e], mn[e], d[e], dmin[e])
        for e in range(experts)
    ]
    x_cpu = x.cpu()
    expected = torch.stack(
        [
            torch.stack(
                [weights[int(ids[t, s])] @ x_cpu[t] for s in range(ids.shape[1])]
            )
            for t in range(x.shape[0])
        ]
    )
    assert got.shape == (2, 4, out)
    torch.testing.assert_close(
        got.cpu(), expected, rtol=1e-4, atol=1e-4
    )


@requires_cuda
def test_grouped_gemv_bf16_input():
    experts, out, in_dim = 2, 32, 256
    qs, sc, mn, d, dmin = _rand_blocks(experts, out, in_dim, seed=2)
    g = torch.Generator().manual_seed(3)
    x = torch.randn(1, in_dim, generator=g).bfloat16().to("cuda")
    ids = torch.tensor([[1, 0]], dtype=torch.int64).to("cuda")

    got = q4k_grouped_expert_gemm_static(
        x, ids, qs.cuda(), sc.cuda(), mn.cuda(), d.cuda(), dmin.cuda()
    )
    weights = [
        _dequant_reference(qs[e], sc[e], mn[e], d[e], dmin[e]).cuda()
        for e in range(experts)
    ]
    expected = torch.stack(
        [weights[1] @ x[0].float(), weights[0] @ x[0].float()]
    )
    torch.testing.assert_close(got[0], expected, rtol=1e-4, atol=1e-4)


@requires_cuda
def test_grouped_gemv_dot_path_matches_reference():
    experts, out, in_dim = 3, 64, 512
    qs, sc, mn, d, dmin = _rand_blocks(experts, out, in_dim, seed=0)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, in_dim, generator=g).to("cuda")
    ids = torch.tensor([[0, 2, 1, 2], [1, 1, 0, 2]], dtype=torch.int32).to(
        "cuda"
    )

    got = q4k_grouped_expert_gemm_static(
        x,
        ids,
        qs.cuda(),
        sc.cuda(),
        mn.cuda(),
        d.cuda(),
        dmin.cuda(),
        use_dot=True,
    )

    weights = [
        _dequant_reference(qs[e], sc[e], mn[e], d[e], dmin[e])
        for e in range(experts)
    ]
    x_cpu = x.cpu()
    # Reference for the MMA path: the same BF16-rounded operands, FP32
    # accumulation -- isolates accumulation order from operand rounding.
    expected = torch.stack(
        [
            torch.stack(
                [
                    weights[int(ids[t, s])].bfloat16().float()
                    @ x_cpu[t].bfloat16().float()
                    for s in range(ids.shape[1])
                ]
            )
            for t in range(x.shape[0])
        ]
    )
    torch.testing.assert_close(got.cpu(), expected, rtol=1e-3, atol=1e-3)


@pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q4_K_M GGUF to run",
)
@requires_cuda
def test_grouped_gemv_real_checkpoint_expert():
    """Real file: kernel blocks vs the loader's independent dequant path."""
    from reference.gguf_loader import GGUFLoader

    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    name = "blk.0.ffn_gate_up_exps.weight"
    expert = 3
    qs, sc, mn, d, dmin = loader.q4k_expert_blocks(name, expert)
    full = loader.tensor_outer_slice(name, expert, expert + 1)[0]  # [out, in]
    in_dim = full.shape[1]
    g = torch.Generator().manual_seed(4)
    x = torch.randn(1, in_dim, generator=g).to("cuda")

    got = q4k_grouped_expert_gemm_static(
        x,
        torch.tensor([[0]], dtype=torch.int32).to("cuda"),
        qs[None].cuda(),
        sc[None].cuda(),
        mn[None].cuda(),
        d[None].cuda(),
        dmin[None].cuda(),
    )
    expected = (full.cuda() @ x[0]).reshape(1, 1, -1)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-2)


# -- grouped prefill GEMM -------------------------------------------------


def _gemm_reference(x, expert_ids, qs, sc, mn, d, dmin):
    """[T, S, out] FP32 reference: per-expert dequant, then x @ W.T."""
    weights = torch.stack(
        [
            _dequant_reference(qs[e], sc[e], mn[e], d[e], dmin[e])
            for e in range(qs.shape[0])
        ]
    )
    ids = expert_ids.cpu()
    x_cpu = x.cpu().float()
    out = torch.empty(
        (x.shape[0], ids.shape[1], weights.shape[1]), dtype=torch.float32
    )
    for t in range(x.shape[0]):
        for s in range(ids.shape[1]):
            out[t, s] = weights[int(ids[t, s])] @ x_cpu[t]
    return out


def _exact_blocks(experts, out, in_dim, seed):
    """Blocks whose dequantized weights are exactly BF16-representable.

    ``d == dmin == 2**-7`` and ``sc``/``mn`` < 16 keep every weight
    ``2**-7 * (sc*q - mn)`` an integer of magnitude < 256, i.e. exact in
    BF16 -- so the tensor-core operand rounding is a no-op and the
    comparison can assert FP32-accumulation accuracy (1e-4).
    """
    g = torch.Generator().manual_seed(seed)
    blocks = in_dim // 256
    qs = torch.randint(
        0, 256, (experts, out, blocks, 128), dtype=torch.uint8, generator=g
    )
    sc = torch.randint(
        0, 16, (experts, out, blocks, 8), dtype=torch.uint8, generator=g
    )
    mn = torch.randint(
        0, 16, (experts, out, blocks, 8), dtype=torch.uint8, generator=g
    )
    d = torch.full((experts, out, blocks), 2.0**-7, dtype=torch.float16)
    dmin = torch.full((experts, out, blocks), 2.0**-7, dtype=torch.float16)
    return qs, sc, mn, d, dmin


def _assert_gemm_close(got, expected):
    """Compare against the FP32 reference at BF16-dot precision.

    The kernel rounds the dequantized weights to BF16 for the tensor
    cores, so the error is ~2**-9 relative to the magnitude of the
    summands -- which is the row scale, not each output element (outputs
    can cancel).  atol is therefore 2% of the output RMS.
    """
    atol = 2e-2 * expected.pow(2).mean().sqrt().item()
    torch.testing.assert_close(got, expected, rtol=2e-2, atol=atol)


@requires_cuda
@pytest.mark.parametrize("num_tokens", [1, 8, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_grouped_gemm_matches_dequant_reference(num_tokens, dtype):
    experts, out, in_dim = 4, 128, 512
    blocks = _rand_blocks(experts, out, in_dim, seed=10 + num_tokens)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(num_tokens, in_dim, generator=g).to("cuda").to(dtype)
    ids = torch.randint(0, experts, (num_tokens, 8), generator=g).to("cuda")

    got = q4k_grouped_expert_gemm_capturable(
        x, ids, *[t.cuda() for t in blocks]
    )
    expected = _gemm_reference(x, ids, *blocks)

    assert got.shape == (num_tokens, 8, out)
    _assert_gemm_close(got.cpu(), expected)


@requires_cuda
def test_grouped_gemm_exact_bf16_weights_1e4():
    experts, out, in_dim = 3, 128, 512
    blocks = _exact_blocks(experts, out, in_dim, seed=5)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(16, in_dim, generator=g).to("cuda").to(torch.bfloat16)
    ids = torch.randint(0, experts, (16, 8), generator=g).to("cuda")

    got = q4k_grouped_expert_gemm_capturable(
        x, ids, *[t.cuda() for t in blocks]
    )
    expected = _gemm_reference(x, ids, *blocks)
    torch.testing.assert_close(got.cpu(), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q4_K_M GGUF to run",
)
@requires_cuda
def test_grouped_gemm_real_checkpoint_expert():
    """Real file: GEMM output vs the loader's independent dequant path."""
    from reference.gguf_loader import GGUFLoader

    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    name = "blk.0.ffn_gate_up_exps.weight"
    expert = 3
    qs, sc, mn, d, dmin = loader.q4k_expert_blocks(name, expert)
    full = loader.tensor_outer_slice(name, expert, expert + 1)[0]  # [out, in]
    in_dim = full.shape[1]
    g = torch.Generator().manual_seed(6)
    x = torch.randn(4, in_dim, generator=g).to("cuda").to(torch.bfloat16)
    ids = torch.zeros(4, 8, dtype=torch.int32, device="cuda")

    got = q4k_grouped_expert_gemm_capturable(
        x,
        ids,
        qs[None].cuda(),
        sc[None].cuda(),
        mn[None].cuda(),
        d[None].cuda(),
        dmin[None].cuda(),
    )
    expected = x.cpu().float() @ full.T  # [T, out]
    _assert_gemm_close(got[:, 0, :].cpu(), expected)


@requires_cuda
def test_grouped_gemm_skewed_routing():
    # All rows to one expert: the token stride loop must cover many
    # token blocks for a single group.
    experts, out, in_dim = 4, 64, 256
    blocks = _rand_blocks(experts, out, in_dim, seed=7)
    x = (
        torch.randn(256, in_dim, device="cuda")
        .to(torch.bfloat16)
    )
    ids = torch.full((256, 8), 3, device="cuda", dtype=torch.int64)
    ids[:, ::2] = 1

    got = q4k_grouped_expert_gemm_capturable(
        x, ids, *[t.cuda() for t in blocks], grid_z=2
    )
    expected = _gemm_reference(x, ids, *blocks)
    _assert_gemm_close(got.cpu(), expected)


@requires_cuda
@pytest.mark.parametrize("grid_z", [1, 4])
def test_grouped_gemm_grid_order_bit_exact(grid_z):
    # Launch-order-only knobs: outputs must be bit-identical.
    experts, out, in_dim = 8, 128, 512
    blocks = _rand_blocks(experts, out, in_dim, seed=13)
    blocks = [t.cuda() for t in blocks]
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn((128, in_dim), device="cuda", generator=g).to(
        torch.bfloat16
    )
    ids = torch.randint(0, experts, (128, 8), device="cuda", generator=g)

    plain = q4k_grouped_expert_gemm_capturable(
        x, ids, *blocks, grid_z=1, grid_swizzle=False
    )
    swizzled = q4k_grouped_expert_gemm_capturable(
        x, ids, *blocks, grid_z=grid_z, grid_swizzle=True
    )
    torch.testing.assert_close(swizzled, plain, rtol=0.0, atol=0.0)


@requires_cuda
def test_grouped_gemm_is_graph_capturable():
    experts, out, in_dim = 16, 128, 512
    blocks = [t.cuda() for t in _rand_blocks(experts, out, in_dim, seed=11)]
    g = torch.Generator(device="cuda").manual_seed(0)
    x_static = torch.randn((32, in_dim), device="cuda", generator=g).to(
        torch.bfloat16
    )
    ids_static = torch.randint(
        0, experts, (32, 8), device="cuda", generator=g
    )

    def run():
        return q4k_grouped_expert_gemm_capturable(
            x_static, ids_static, *blocks
        )

    # Warm up (compile + pool allocations) on a side stream.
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
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_out, expected, rtol=0.0, atol=0.0)

    # New input values (same buffers/shapes): replay must track eager.
    x_static.normal_(generator=g)
    ids_static.copy_(
        torch.randint(0, experts, (32, 8), device="cuda", generator=g)
    )
    expected2 = run()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_out, expected2, rtol=0.0, atol=0.0)


@requires_cuda
@pytest.mark.parametrize("round_bf16", [True, False])
def test_weighted_sum_matches_two_step(round_bf16):
    # Down-projection shape: x rows are flattened (token, slot) rows.
    experts, out, in_dim = 8, 128, 256
    blocks = [t.cuda() for t in _rand_blocks(experts, out, in_dim, seed=17)]
    slots, num_tokens = 8, 32
    rows = num_tokens * slots
    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn((rows, in_dim), device="cuda", generator=g).to(
        torch.bfloat16
    )
    ids = torch.randint(0, experts, (rows, 1), device="cuda", generator=g)
    weights = torch.rand((rows,), device="cuda", generator=g)

    fused = q4k_grouped_expert_gemm_capturable_weighted_sum(
        x, ids, *blocks, weights, out_slots=slots, round_bf16=round_bf16
    )
    plain = q4k_grouped_expert_gemm_capturable(x, ids, *blocks).reshape(
        num_tokens, slots, out
    )
    if round_bf16:
        plain = plain.to(torch.bfloat16).float()
    expected = (plain * weights.reshape(num_tokens, slots, 1)).sum(dim=1)
    # Same FP32 math; only the slot-reduction order differs.
    torch.testing.assert_close(fused, expected, rtol=1e-4, atol=1e-4)


@requires_cuda
def test_grouped_gemm_rejects_bad_inputs():
    blocks = [t.cuda() for t in _rand_blocks(4, 64, 256, seed=0)]
    qs, sc, mn, d, dmin = blocks
    x = torch.randn((2, 256), device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros((2, 8), dtype=torch.int32, device="cuda")

    with pytest.raises(TypeError):
        q4k_grouped_expert_gemm_capturable(
            x, ids, qs.float(), sc, mn, d, dmin
        )
    with pytest.raises(ValueError):
        q4k_grouped_expert_gemm_capturable(
            x, ids[:-1], qs, sc, mn, d, dmin
        )
    with pytest.raises(ValueError):
        q4k_grouped_expert_gemm_capturable(
            torch.randn((2, 255), device="cuda"), ids, qs, sc, mn, d, dmin
        )
    with pytest.raises(TypeError):
        q4k_grouped_expert_gemm_capturable(
            x, ids.float(), qs, sc, mn, d, dmin
        )


@pytest.mark.skipif(
    not os.environ.get("INKLING_BENCH"),
    reason="set INKLING_BENCH=1 to run the timing comparison",
)
@requires_cuda
def test_benchmark_vs_q8_grouped(capsys):
    from kernels.q8_grouped_gemm import q8_grouped_expert_gemm_capturable

    experts, out, in_dim = 128, 2304, 2304
    tokens, slots = 512, 8
    qs, sc, mn, d, dmin = [
        t.cuda() for t in _rand_blocks(experts, out, in_dim, seed=23)
    ]
    g = torch.Generator(device="cpu").manual_seed(0)
    q8_scales = (
        torch.rand(experts, out, in_dim // 32, generator=g) * 0.001 + 0.0003
    ).half().cuda()
    q8_quants = torch.randint(
        -127, 128, (experts, out, in_dim // 32, 32), generator=g
    ).to(torch.int8).cuda()
    x = torch.randn(tokens, in_dim, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(
        0, experts, (tokens, slots), device="cuda",
        generator=torch.Generator(device="cuda").manual_seed(0),
    )

    def bench(fn, iters=100):
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters * 1000.0

    q4_us = bench(
        lambda: q4k_grouped_expert_gemm_capturable(
            x, ids, qs, sc, mn, d, dmin
        )
    )
    q8_us = bench(
        lambda: q8_grouped_expert_gemm_capturable(x, ids, q8_scales, q8_quants)
    )
    with capsys.disabled():
        print(
            f"\nT={tokens} S={slots} E={experts} out={out} in={in_dim}: "
            f"Q4_K {q4_us:.1f} us vs Q8_0 {q8_us:.1f} us "
            f"({q8_us / q4_us:.2f}x)"
        )
