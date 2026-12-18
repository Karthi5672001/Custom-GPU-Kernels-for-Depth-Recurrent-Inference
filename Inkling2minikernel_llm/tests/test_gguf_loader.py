"""Tests for the GGUF loader (synthetic files + optional real-file smoke).

Synthetic GGUFs are written byte-for-byte here (header, alignment
padding, tensor data) so the parser and the Q8_0/K-quant dequantizers
are tested without any real checkpoint.  K-quant expectations are scalar
references ported literally from llama.cpp's dequantize_row_q4_K/q5_K/
q6_K.  A smoke test against the real file runs only when
INKLING_GGUF_PATH is set.
"""

from __future__ import annotations

import os
import random
import struct

import pytest
import torch

from reference.gguf_loader import (
    GGUFLoader,
    load_core_msg_queries,
    load_gate_weights,
)

D = 2304
R = 64


def _string(text):
    encoded = text.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _write_gguf(path, tensors, alignment=32):
    """tensors: list of (name, raw_dims_tuple, type_id, data_bytes)."""
    header = b"GGUF" + struct.pack("<I", 3)
    header += struct.pack("<Q", len(tensors))
    header += struct.pack("<Q", 1)  # one metadata KV
    header += _string("general.alignment")
    header += struct.pack("<I", 4)  # UINT32
    header += struct.pack("<I", alignment)

    offsets = []
    offset = 0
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
    return path


def _f32_bytes(values):
    return struct.pack(f"<{len(values)}f", *values)


def _small_synthetic(path):
    tensors = [
        ("a_f32", (3, 2), 0, _f32_bytes([0, 1, 2, 3, 4, 5])),
        ("c_bf16", (2,), 30, struct.pack("<HH", 0x3F80, 0x4000)),
    ]
    # Q8_0: one block, scale 0.5, quants -16..15
    quants = bytes((q & 0xFF) for q in range(-16, 16))
    q8_data = struct.pack("<e", 0.5) + quants
    tensors.append(("b_q8", (32,), 8, q8_data))
    return _write_gguf(path, tensors)


def test_loader_reads_f32_bf16_q8(tmp_path):
    loader = GGUFLoader(_small_synthetic(tmp_path / "small.gguf"))

    a = loader.tensor("a_f32")
    assert a.shape == (2, 3)  # reversed GGUF dims
    assert a.tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]

    c = loader.tensor("c_bf16")
    assert c.dtype == torch.bfloat16
    assert c.tolist() == [1.0, 2.0]

    b = loader.tensor("b_q8")
    assert b.dtype == torch.float32
    expected = [q * 0.5 for q in range(-16, 16)]
    assert b.tolist() == expected

    with pytest.raises(KeyError):
        loader.tensor("missing")


def test_q8_matrix_slice_synthetic(tmp_path):
    # One row, 64 inputs = 2 Q8 blocks: scales 0.5 / -0.25, quants ramp.
    quants_row0 = bytes((q & 0xFF) for q in range(-16, 16))
    quants_row1 = bytes((q & 0xFF) for q in range(16, -16, -1))
    data = (
        struct.pack("<e", 0.5) + quants_row0
        + struct.pack("<e", 0.5) + quants_row1
        + struct.pack("<e", -0.25) + quants_row1
        + struct.pack("<e", -0.25) + quants_row0
    )
    path = _write_gguf(
        tmp_path / "q8.gguf",
        [("w", (64, 2), 8, data)],
    )
    loader = GGUFLoader(path)

    scales, quants = loader.q8_matrix("w", 1, 2)
    assert scales.shape == (1, 2)
    assert quants.shape == (1, 2, 32)
    assert scales.dtype == torch.float16
    assert quants.dtype == torch.int8
    assert scales.tolist() == [[-0.25, -0.25]]
    assert quants[0, 0].tolist() == list(range(16, -16, -1))

    # Dequantized full tensor agrees with the split blocks.
    full = loader.tensor("w")
    manual = quants.float() * scales.float().unsqueeze(-1)
    torch.testing.assert_close(
        full[1], manual.reshape(-1), rtol=0.0, atol=0.0
    )


def test_q8_expert_blocks_synthetic(tmp_path):
    # 3-D tensor [2 experts, 64 out, 64 in]: 2 blocks/row, 128 bytes/row.
    def expert_bytes(scale, start):
        out = b""
        for _ in range(64):
            for _block in range(2):
                quants = bytes(((start + i) & 0xFF) for i in range(32))
                out += struct.pack("<e", scale) + quants
        return out

    data = expert_bytes(0.5, 0) + expert_bytes(-0.25, 100)
    path = _write_gguf(
        tmp_path / "experts.gguf",
        [("exps", (64, 64, 2), 8, data)],
    )
    loader = GGUFLoader(path)

    scales0, quants0 = loader.q8_expert_blocks("exps", 0)
    scales1, quants1 = loader.q8_expert_blocks("exps", 1)

    assert scales0.shape == (64, 2)
    assert quants0.shape == (64, 2, 32)
    assert scales0.dtype == torch.float16
    assert quants0.dtype == torch.int8
    assert scales0[0, 0].item() == 0.5
    assert scales1[0, 0].item() == -0.25
    # Expert 1 quants start at offset 100.
    assert quants1[0, 0, :4].tolist() == [100, 101, 102, 103]
    assert quants0[0, 0, :4].tolist() == [0, 1, 2, 3]

    with pytest.raises(ValueError):
        loader.q8_expert_blocks("exps", 2)


def test_loader_shapes_and_names(tmp_path):
    loader = GGUFLoader(_small_synthetic(tmp_path / "small.gguf"))
    assert set(loader.tensor_names) == {"a_f32", "b_q8", "c_bf16"}
    assert loader.tensor_shape("a_f32") == (2, 3)
    assert loader.tensor_type_id("a_f32") == 0
    assert loader.tensor_type_id("b_q8") == 8
    assert loader.tensor_type_id("c_bf16") == 30
    assert loader.has("b_q8")
    assert not loader.has("nope")


# --- K-quants: scalar references ported from llama.cpp ----------------------


def _f16(raw):
    return struct.unpack("<e", raw)[0]


def _ref_scale_min(scales, j):
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    return (
        (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
        (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
    )


def _ref_q4_k(block):
    d, dmin = _f16(block[0:2]), _f16(block[2:4])
    scales, qs = block[4:16], block[16:144]
    out = []
    is_, qi = 0, 0
    for _ in range(0, 256, 64):
        sc, m = _ref_scale_min(scales, is_ + 0)
        d1, m1 = d * sc, dmin * m
        sc, m = _ref_scale_min(scales, is_ + 1)
        d2, m2 = d * sc, dmin * m
        for l in range(32):
            out.append(d1 * (qs[qi + l] & 0xF) - m1)
        for l in range(32):
            out.append(d2 * (qs[qi + l] >> 4) - m2)
        qi += 32
        is_ += 2
    return out


def _ref_q5_k(block):
    d, dmin = _f16(block[0:2]), _f16(block[2:4])
    scales, qh, ql = block[4:16], block[16:48], block[48:176]
    out = []
    is_, qi = 0, 0
    u1, u2 = 1, 2
    for _ in range(0, 256, 64):
        sc, m = _ref_scale_min(scales, is_ + 0)
        d1, m1 = d * sc, dmin * m
        sc, m = _ref_scale_min(scales, is_ + 1)
        d2, m2 = d * sc, dmin * m
        for l in range(32):
            out.append(d1 * ((ql[qi + l] & 0xF) + (16 if qh[l] & u1 else 0)) - m1)
        for l in range(32):
            out.append(d2 * ((ql[qi + l] >> 4) + (16 if qh[l] & u2 else 0)) - m2)
        qi += 32
        is_ += 2
        u1 <<= 2
        u2 <<= 2
    return out


def _ref_q6_k(block):
    d = _f16(block[208:210])
    ql, qh = block[0:128], block[128:192]
    sc = struct.unpack("<16b", block[192:208])
    y = [0.0] * 256
    pos = 0
    for _ in range(0, 256, 128):
        for l in range(32):
            is_ = l // 16
            q1 = ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32
            y[pos + l + 0] = d * sc[is_ + 0] * q1
            y[pos + l + 32] = d * sc[is_ + 2] * q2
            y[pos + l + 64] = d * sc[is_ + 4] * q3
            y[pos + l + 96] = d * sc[is_ + 6] * q4
        pos += 128
        ql = ql[64:]
        qh = qh[32:]
        sc = sc[8:]
    return y


def _k_block_bytes(block_bytes, seed, type_id):
    rng = random.Random(seed)
    data = bytearray(rng.randrange(256) for _ in range(block_bytes))
    if type_id in (12, 13):
        data[0:2] = struct.pack("<e", 0.5)
        data[2:4] = struct.pack("<e", 0.25)
    else:
        data[208:210] = struct.pack("<e", 0.125)
    return bytes(data)


@pytest.mark.parametrize(
    "type_id,block_bytes,ref",
    [
        (12, 144, _ref_q4_k),
        (13, 176, _ref_q5_k),
        (14, 210, _ref_q6_k),
    ],
)
def test_k_quant_dequant_matches_llama_cpp_reference(
    tmp_path, type_id, block_bytes, ref
):
    blocks = [
        _k_block_bytes(block_bytes, seed=100 + i, type_id=type_id)
        for i in range(2)
    ]
    path = _write_gguf(
        tmp_path / f"k{type_id}.gguf",
        [("w", (256, 2), type_id, b"".join(blocks))],
    )
    loader = GGUFLoader(path)

    full = loader.tensor("w")
    expected = torch.tensor([ref(b) for b in blocks], dtype=torch.float32)
    assert full.shape == (2, 256)
    torch.testing.assert_close(full, expected, rtol=1e-6, atol=0.0)

    # Outer slices decode the same rows from the same block-aligned bytes.
    row = loader.tensor_outer_slice("w", 1, 2)
    torch.testing.assert_close(row, expected[1:2], rtol=0.0, atol=0.0)


def _ref_q5_0(block):
    d = _f16(block[0:2])
    qh = struct.unpack("<I", block[2:6])[0]
    qs = block[6:22]
    out = [0.0] * 32
    for j in range(16):
        xh0 = ((qh >> j) << 4) & 0x10
        xh1 = (qh >> (j + 12)) & 0x10
        x0 = ((qs[j] & 0x0F) | xh0) - 16
        x1 = ((qs[j] >> 4) | xh1) - 16
        out[j] = x0 * d
        out[j + 16] = x1 * d
    return out


def test_q5_0_expert_blocks_as_q8_exact(tmp_path):
    rng = random.Random(99)
    rows, blocks, experts = 4, 2, 2
    data = bytearray()
    for _ in range(experts * rows * blocks):
        blk = bytearray(rng.randrange(256) for _ in range(22))
        blk[0:2] = struct.pack("<e", rng.choice([0.5, 0.25, -0.125]))
        data += blk
    path = _write_gguf(
        tmp_path / "q5_exps.gguf",
        [("e", (32 * blocks, rows, experts), 6, bytes(data))],
    )
    loader = GGUFLoader(path)
    full = loader.tensor("e")  # [experts, rows, cols] FP32

    for e in range(experts):
        scales, quants = loader.q5_0_expert_blocks_as_q8("e", e)
        assert scales.dtype == torch.float16
        assert quants.dtype == torch.int8
        manual = quants.float() * scales.float().unsqueeze(-1)
        torch.testing.assert_close(
            full[e].reshape(-1), manual.reshape(-1), rtol=0.0, atol=0.0
        )


def test_q5_0_dequant_matches_llama_cpp_reference(tmp_path):
    rng = random.Random(42)
    blocks = []
    for _ in range(2):
        data = bytearray(rng.randrange(256) for _ in range(22))
        data[0:2] = struct.pack("<e", 0.25)
        blocks.append(bytes(data))
    path = _write_gguf(
        tmp_path / "q5_0.gguf", [("w", (32, 2), 6, b"".join(blocks))]
    )
    loader = GGUFLoader(path)
    expected = torch.tensor(
        [_ref_q5_0(b) for b in blocks], dtype=torch.float32
    )
    torch.testing.assert_close(
        loader.tensor("w"), expected, rtol=1e-6, atol=0.0
    )


def _msg_query_file(path):
    tensors = []
    for layer in range(6, 18):
        data = struct.pack("<f", float(layer)) * (4 * D)
        tensors.append(
            (f"blk.{layer}.loop_msg_query.weight", (D, 4), 0, data)
        )
    return _write_gguf(path, tensors)


def test_load_core_msg_queries_synthetic(tmp_path):
    loader = GGUFLoader(_msg_query_file(tmp_path / "queries.gguf"))
    stacked = load_core_msg_queries(loader)

    assert stacked.shape == (12, 4, D)
    for local_idx, layer in enumerate(range(6, 18)):
        assert torch.equal(
            stacked[local_idx],
            torch.full((4, D), float(layer)),
        )


def test_load_gate_weights_synthetic(tmp_path):
    tensors = []
    for prefix in ("q", "k", "v", "ffn"):
        tensors.append(
            (
                f"blk.6.loop_{prefix}_ctrl_down.weight",
                (2 * D, R),
                0,
                b"\x00" * (R * 2 * D * 4),
            )
        )
        tensors.append(
            (
                f"blk.6.loop_{prefix}_ctrl_forget.weight",
                (R, D),
                0,
                b"\x00" * (D * R * 4),
            )
        )
        tensors.append(
            (
                f"blk.6.loop_{prefix}_ctrl_gain.weight",
                (R, D),
                0,
                b"\x00" * (D * R * 4),
            )
        )
    loader = GGUFLoader(_write_gguf(tmp_path / "gates.gguf", tensors))

    gates = load_gate_weights(loader, 6)

    assert set(gates) == {"Q", "K", "V", "MOE"}
    for down, forget, gain in gates.values():
        assert down.shape == (R, 2 * D)
        assert forget.shape == (D, R)
        assert gain.shape == (D, R)

    with pytest.raises(ValueError):
        load_gate_weights(loader, 5)


@pytest.mark.skipif(
    not os.environ.get("INKLING_GGUF_PATH"),
    reason="set INKLING_GGUF_PATH to the real Q8_0 GGUF to run",
)
def test_real_gguf_smoke():
    loader = GGUFLoader(os.environ["INKLING_GGUF_PATH"])

    queries = load_core_msg_queries(loader)
    assert queries.shape == (12, 4, D)
    assert torch.isfinite(queries).all()

    gates = load_gate_weights(loader, 6)
    assert set(gates) == {"Q", "K", "V", "MOE"}
    for stream_name, (down, forget, gain) in gates.items():
        assert down.shape == (R, 2 * D), stream_name
        assert forget.shape == (D, R), stream_name
        assert gain.shape == (D, R), stream_name
        assert torch.isfinite(down).all(), stream_name
