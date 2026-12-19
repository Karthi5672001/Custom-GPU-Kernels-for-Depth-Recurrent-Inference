"""Tests for the static Q5_0 grouped expert GEMV."""

from __future__ import annotations

import os

import pytest
import torch

from kernels.q50_grouped_gemm import q5_0_grouped_expert_gemm_static

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA-capable GPU is required"
)


def _rand_blocks(experts, out, in_dim, seed):
    g = torch.Generator().manual_seed(seed)
    blocks = in_dim // 32
    qs = torch.randint(
        0, 256, (experts, out, blocks, 16), dtype=torch.uint8, generator=g
    )
    qh = torch.randint(
        -2**31, 2**31 - 1, (experts, out, blocks), generator=g, dtype=torch.int32
    )
    d = (torch.rand(experts, out, blocks, generator=g) * 0.01 + 0.001).half()
    return qs, qh, d


def _dequant_reference(qs, qh, d):
    """[out, in] FP32 weights from one expert's Q5_0 blocks."""
    out, blocks = qs.shape[0], qs.shape[1]
    j = torch.arange(16)
    xh0 = ((qh[:, :, None] >> j) & 1) << 4
    xh1 = ((qh[:, :, None] >> (j + 16)) & 1) << 4
    lo = ((qs.int() & 0xF) | xh0) - 16
    hi = ((qs.int() >> 4) | xh1) - 16
    values = torch.cat([lo, hi], dim=-1).float()  # [out, blocks, 32]
    return (values * d.float()[:, :, None]).reshape(out, -1)


def _expected(x, ids, blocks, experts):
    weights = [
        _dequant_reference(*[t[e] for t in blocks]) for e in range(experts)
    ]
    x_cpu = x.cpu()
    return torch.stack(
        [
            torch.stack(
                [
                    weights[int(ids[t, s])] @ x_cpu[t]
                    for s in range(ids.shape[1])
                ]
            )
            for t in range(x.shape[0])
        ]
    )


@requires_cuda
def test_grouped_gemv_matches_dequant_reference():
    experts, out, in_dim = 3, 64, 256
    blocks = _rand_blocks(experts, out, in_dim, seed=0)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, in_dim, generator=g).to("cuda")
    ids = torch.tensor([[0, 2, 1, 2], [1, 1, 0, 2]], dtype=torch.int32).to(
        "cuda"
    )

    got = q5_0_grouped_expert_gemm_static(
        x,
        ids,
        blocks[0].cuda(),
        blocks[1].cuda(),
        blocks[2].cuda(),
    )
    expected = _expected(x, ids, blocks, experts)
    assert got.shape == (2, 4, out)
    torch.testing.assert_close(got.cpu(), expected, rtol=1e-4, atol=1e-4)


@requires_cuda
def test_weighted_epilogue_matches_two_step():
    experts, out, in_dim = 2, 32, 256
    blocks = _rand_blocks(experts, out, in_dim, seed=2)
    g = torch.Generator().manual_seed(3)
    x = torch.randn(1, in_dim, generator=g).to("cuda")
    ids = torch.tensor([[1, 0]], dtype=torch.int64).to("cuda")
    weights = torch.tensor([[0.25, 0.75]], device="cuda")

    plain = q5_0_grouped_expert_gemm_static(
        x, ids, blocks[0].cuda(), blocks[1].cuda(), blocks[2].cuda()
    )
    got = q5_0_grouped_expert_gemm_static(
        x,
        ids,
        blocks[0].cuda(),
        blocks[1].cuda(),
        blocks[2].cuda(),
        row_weights=weights.reshape(-1),
        round_bf16=True,
    )
    expected = plain[0].to(torch.bfloat16).float() * weights.reshape(-1, 1)
    torch.testing.assert_close(got[0], expected, rtol=0.0, atol=0.0)


@pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q4_K_M GGUF to run",
)
@requires_cuda
def test_q5_0_real_checkpoint_expert():
    """Real file: native blocks vs the loader's independent dequant path."""
    from reference.gguf_loader import GGUFLoader

    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    name = "blk.6.ffn_down_exps.weight"
    assert loader.tensor_type_id(name) == 6
    expert = 3
    qs, qh, d = loader.q5_0_expert_blocks(name, expert)
    full = loader.tensor_outer_slice(name, expert, expert + 1)[0]
    g = torch.Generator().manual_seed(4)
    x = torch.randn(1, full.shape[1], generator=g).to("cuda")

    got = q5_0_grouped_expert_gemm_static(
        x,
        torch.tensor([[0]], dtype=torch.int32).to("cuda"),
        qs[None].cuda(),
        qh[None].cuda(),
        d[None].cuda(),
    )
    expected = (full.cuda() @ x[0]).reshape(1, 1, -1)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-2)
