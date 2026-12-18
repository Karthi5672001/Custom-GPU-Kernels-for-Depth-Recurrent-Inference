"""Tests for the static Q4_K grouped expert GEMV."""

from __future__ import annotations

import os

import pytest
import torch

from kernels.q4k_grouped_gemm import q4k_grouped_expert_gemm_static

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
