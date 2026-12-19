"""Tests for the Q6_K output-head GEMV."""

from __future__ import annotations

import os
import random
import struct

import pytest
import torch

from kernels.q6k_head import q6k_head_gemv

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA-capable GPU is required"
)


def _write_gguf(path, tensors, alignment=32):
    def _string(text):
        encoded = text.encode("utf-8")
        return struct.pack("<Q", len(encoded)) + encoded

    header = b"GGUF" + struct.pack("<I", 3)
    header += struct.pack("<Q", len(tensors))
    header += struct.pack("<Q", 0)
    offset = 0
    offsets = []
    for _, _, _, data in tensors:
        offsets.append(offset)
        offset += len(data)
    for (name, dims, type_id, _), tensor_offset in zip(tensors, offsets):
        header += _string(name)
        header += struct.pack("<I", len(dims))
        for dim in dims:
            header += struct.pack("<Q", dim)
        header += struct.pack("<I", type_id)
        header += struct.pack("<Q", tensor_offset)
    padding = (-len(header)) % alignment
    path.write_bytes(
        header + b"\x00" * padding + b"".join(t[3] for t in tensors)
    )


def _q6k_tensor(tmp_path, rows, blocks, seed):
    rng = random.Random(seed)
    data = bytearray()
    for _ in range(rows * blocks):
        blk = bytearray(rng.randrange(256) for _ in range(210))
        blk[208:210] = struct.pack("<e", rng.choice([0.0625, 0.125, 0.25]))
        data += blk
    path = tmp_path / f"q6k_{rows}_{blocks}_{seed}.gguf"
    _write_gguf(path, [("w", (256 * blocks, rows), 14, bytes(data))])
    return path


@requires_cuda
def test_q6k_head_gemv_matches_bf16_operand_reference(tmp_path):
    from reference.gguf_loader import GGUFLoader

    rows, blocks = 160, 2
    loader = GGUFLoader(_q6k_tensor(tmp_path, rows, blocks, seed=0))
    qv, s = loader.q6k_head_blocks("w")
    weight = loader.tensor("w")  # independent fp32 dequant
    g = torch.Generator().manual_seed(1)
    x = torch.randn(256 * blocks, generator=g).to("cuda")

    got = q6k_head_gemv(x, qv.cuda(), s.cuda())
    expected = weight.cuda().to(torch.bfloat16).float() @ x.to(
        torch.bfloat16
    ).float()
    torch.testing.assert_close(got, expected, rtol=1e-3, atol=1e-3)


@requires_cuda
def test_q6k_head_blocks_match_dequant(tmp_path):
    from reference.gguf_loader import GGUFLoader

    rows, blocks = 33, 2
    loader = GGUFLoader(_q6k_tensor(tmp_path, rows, blocks, seed=2))
    qv, s = loader.q6k_head_blocks("w")
    weight = loader.tensor("w")
    b = qv.int().reshape(rows, blocks, 64, 3)
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    v0 = b0 & 0x3F
    v1 = ((b0 >> 6) | (b1 << 2)) & 0x3F
    v2 = ((b1 >> 4) | (b2 << 4)) & 0x3F
    v3 = b2 >> 2
    vals = (
        torch.stack([v0, v1, v2, v3], dim=-1)
        .reshape(rows, blocks, 256)
        .float()
        - 32.0
    )
    s_exp = s.repeat_interleave(4, dim=-1)
    rebuilt = vals * s_exp.repeat_interleave(4, dim=-1)
    torch.testing.assert_close(
        rebuilt.reshape(rows, -1), weight, rtol=1e-6, atol=0.0
    )


@pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q4_K_M GGUF to run",
)
@requires_cuda
def test_q6k_head_real_checkpoint_rows():
    from reference.gguf_loader import GGUFLoader

    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])
    rows = 256
    qv, s = loader.q6k_head_blocks("output.weight", 0, rows)
    head = loader.tensor_outer_slice("output.weight", 0, rows)
    g = torch.Generator().manual_seed(3)
    x = torch.randn(2304, generator=g).to("cuda")
    got = q6k_head_gemv(x, qv.cuda(), s.cuda())
    expected = head.cuda().to(torch.bfloat16).float() @ x.to(
        torch.bfloat16
    ).float()
    torch.testing.assert_close(got, expected, rtol=1e-3, atol=1e-3)
