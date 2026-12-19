"""GGUF tensor loader (headers + on-demand tensor reads).

Reads tensor data by offset without loading the whole checkpoint:
F32/BF16/F16 tensors are returned as stored; Q8_0 and Q5_0 tensors are
dequantized to FP32 (32-element blocks: fp16 scale + quants), and the
K-quants Q4_K/Q5_K/Q6_K are dequantized from their 256-element
super-blocks (see ``_K_QUANT_TYPES``).
Tensor shapes are reported in PyTorch order (GGUF dims reversed).

Verified-layout helpers build the internal cross-pass query tensor
``[12, 4, 2304]`` and per-layer gate weights from the real GGUF naming
(``blk.{layer}.loop_msg_query.weight`` rows are q, k, v, ffn per the
llama.cpp converter's packing -- see docs/checkpoint_mapping.md).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from loop.contract import CONTRACT, CrossPassStream
from reference.checkpoint_inspect import _GGML_TYPE_NAMES, _Reader
from reference.query_mapping import RawQueryLayout, convert_raw_queries

_HIDDEN_SIZE = CONTRACT.hidden_size
_GATE_RANK = CONTRACT.gate_rank
_GATE_DOWN_WIDTH = CONTRACT.gate_down_width

_KV_SCALAR_FORMATS = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<B", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


@dataclass(frozen=True, slots=True)
class _TensorRecord:
    name: str
    dims: tuple[int, ...]  # raw GGUF order (innermost first)
    type_id: int
    offset: int

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(reversed(self.dims))

    @property
    def num_elements(self) -> int:
        count = 1
        for dim in self.dims:
            count *= dim
        return count


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _dequantize_q8_0(raw: bytes, shape: tuple[int, ...]) -> torch.Tensor:
    count = 1
    for dim in shape:
        count *= dim
    if count % 32 != 0:
        raise ValueError(
            f"Q8_0 element count {count} is not divisible by 32"
        )
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    scales = (
        np.frombuffer(blocks[:, :2].tobytes(), dtype=np.float16)
        .astype(np.float32)
    )
    quants = blocks[:, 2:].view(np.int8).astype(np.float32)
    values = quants * scales[:, None]
    return torch.from_numpy(
        np.ascontiguousarray(values.reshape(shape))
    )


# K-quant super-block: 256 elements, split into 8 sub-blocks of 32.
_QK_K = 256


def _dequantize_q5_0(raw: bytes, shape: tuple[int, ...]) -> torch.Tensor:
    count = 1
    for dim in shape:
        count *= dim
    if count % 32 != 0:
        raise ValueError(
            f"Q5_0 element count {count} is not divisible by 32"
        )
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 22)
    scales = (
        np.frombuffer(blocks[:, :2].tobytes(), dtype=np.float16)
        .astype(np.float32)
    )
    high = np.frombuffer(blocks[:, 2:6].tobytes(), dtype=np.uint32)
    quants = blocks[:, 6:22]
    j = np.arange(16, dtype=np.uint32)
    xh0 = (((high[:, None] >> j) & 1) << 4).astype(np.int32)
    xh1 = (((high[:, None] >> (j + 16)) & 1) << 4).astype(np.int32)
    low = ((quants & 0x0F).astype(np.int32) | xh0) - 16
    upp = ((quants >> 4).astype(np.int32) | xh1) - 16
    values = np.empty((blocks.shape[0], 32), dtype=np.float32)
    values[:, :16] = low * scales[:, None]
    values[:, 16:] = upp * scales[:, None]
    return torch.from_numpy(np.ascontiguousarray(values.reshape(shape)))


def _k_quant_blocks(
    raw: bytes, shape: tuple[int, ...], block_bytes: int
) -> np.ndarray:
    count = 1
    for dim in shape:
        count *= dim
    if count % _QK_K != 0:
        raise ValueError(
            f"K-quant element count {count} is not divisible by {_QK_K}"
        )
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, block_bytes)


def _f16_columns(blocks: np.ndarray, start: int) -> np.ndarray:
    """Decode the fp16 at ``blocks[:, start:start+2]`` to fp32."""
    return (
        np.frombuffer(
            blocks[:, start : start + 2].tobytes(), dtype=np.float16
        ).astype(np.float32)
    )


def _k_quant_scales_min(
    scales: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Unpack the 8 six-bit sub-block scales and mins (get_scale_min_k4)."""
    num_blocks = scales.shape[0]
    sc = np.empty((num_blocks, 8), dtype=np.uint8)
    mn = np.empty((num_blocks, 8), dtype=np.uint8)
    for j in range(4):
        sc[:, j] = scales[:, j] & 0x3F
        mn[:, j] = scales[:, j + 4] & 0x3F
    for j in range(4, 8):
        sc[:, j] = (scales[:, j + 4] & 0x0F) | ((scales[:, j - 4] >> 6) << 4)
        mn[:, j] = (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)
    return sc, mn


def _k_quant_sub_blocks(qs: np.ndarray) -> np.ndarray:
    """[blocks, 128] packed nibbles -> [blocks, 8, 32] sub-blocks.

    llama.cpp order: for each 32-byte chunk, the low nibbles are the next
    sub-block and the high nibbles the one after.
    """
    num_blocks = qs.shape[0]
    low = (qs & 0x0F).astype(np.float32).reshape(num_blocks, 4, 32)
    high = (qs >> 4).astype(np.float32).reshape(num_blocks, 4, 32)
    return np.stack([low, high], axis=2).reshape(num_blocks, 8, 32)


def _split_q4k_blocks(
    blocked: np.ndarray,
) -> tuple[torch.Tensor, ...]:
    """[rows, blocks, 144] raw Q4_K -> (qs, sc, mn, d, dmin) split form."""
    rows, blocks = blocked.shape[0], blocked.shape[1]
    sc, mn = _k_quant_scales_min(blocked[:, :, 4:16].reshape(-1, 12))
    return (
        torch.from_numpy(np.ascontiguousarray(blocked[:, :, 16:144])),
        torch.from_numpy(sc.reshape(rows, blocks, 8)),
        torch.from_numpy(mn.reshape(rows, blocks, 8)),
        torch.from_numpy(
            np.ascontiguousarray(blocked[:, :, 0:2])
            .view(np.float16)
            .reshape(rows, blocks)
            .copy()
        ),
        torch.from_numpy(
            np.ascontiguousarray(blocked[:, :, 2:4])
            .view(np.float16)
            .reshape(rows, blocks)
            .copy()
        ),
    )


def _dequantize_q4_k(raw: bytes, shape: tuple[int, ...]) -> torch.Tensor:
    blocks = _k_quant_blocks(raw, shape, 144)
    d = _f16_columns(blocks, 0)
    dmin = _f16_columns(blocks, 2)
    sc, mn = _k_quant_scales_min(blocks[:, 4:16])
    q = _k_quant_sub_blocks(blocks[:, 16:144])
    values = (
        q * (d[:, None] * sc)[:, :, None]
        - (dmin[:, None] * mn)[:, :, None]
    )
    return torch.from_numpy(np.ascontiguousarray(values).reshape(shape))


def _dequantize_q5_k(raw: bytes, shape: tuple[int, ...]) -> torch.Tensor:
    blocks = _k_quant_blocks(raw, shape, 176)
    d = _f16_columns(blocks, 0)
    dmin = _f16_columns(blocks, 2)
    sc, mn = _k_quant_scales_min(blocks[:, 4:16])
    qh = blocks[:, 16:48]
    q = _k_quant_sub_blocks(blocks[:, 48:176])
    high_bits = np.stack(
        [((qh >> s) & 1).astype(np.float32) for s in range(8)], axis=1
    )
    values = (
        (q + 16.0 * high_bits) * (d[:, None] * sc)[:, :, None]
        - (dmin[:, None] * mn)[:, :, None]
    )
    return torch.from_numpy(np.ascontiguousarray(values).reshape(shape))


def _dequantize_q6_k(raw: bytes, shape: tuple[int, ...]) -> torch.Tensor:
    blocks = _k_quant_blocks(raw, shape, 210)
    num_blocks = blocks.shape[0]
    ql = blocks[:, 0:128]
    qh = blocks[:, 128:192]
    sc = (
        np.frombuffer(blocks[:, 192:208].tobytes(), dtype=np.int8)
        .reshape(num_blocks, 16)
        .astype(np.float32)
    )
    d = _f16_columns(blocks, 208)
    out = np.empty((num_blocks, _QK_K), dtype=np.float32)
    is_index = np.arange(32) // 16
    for half in range(2):
        ql_h = ql[:, half * 64 : (half + 1) * 64]
        qh_h = qh[:, half * 32 : (half + 1) * 32]
        sc_h = sc[:, half * 8 : (half + 1) * 8]
        q1 = (ql_h[:, :32] & 0x0F) | ((qh_h & 0x03) << 4)
        q2 = (ql_h[:, 32:] & 0x0F) | (((qh_h >> 2) & 0x03) << 4)
        q3 = (ql_h[:, :32] >> 4) | (((qh_h >> 4) & 0x03) << 4)
        q4 = (ql_h[:, 32:] >> 4) | (((qh_h >> 6) & 0x03) << 4)
        q = np.stack([q1, q2, q3, q4], axis=1).astype(np.float32) - 32.0
        s = np.stack([sc_h[:, 2 * k + is_index] for k in range(4)], axis=1)
        out[:, half * 128 : (half + 1) * 128] = (
            q * s * d[:, None, None]
        ).reshape(num_blocks, 128)
    return torch.from_numpy(np.ascontiguousarray(out).reshape(shape))


_K_QUANT_TYPES = {
    12: (144, _dequantize_q4_k),  # Q4_K
    13: (176, _dequantize_q5_k),  # Q5_K
    14: (210, _dequantize_q6_k),  # Q6_K
}


class GGUFLoader:
    """Random-access GGUF tensor reader (header parsed once)."""

    def __init__(self, path):
        self._path = Path(path)
        self._records: dict[str, _TensorRecord] = {}
        self._data_start = 0
        self._cache: dict[str, torch.Tensor] = {}
        self._memmap = None
        self.metadata: dict[str, object] = {}
        self._parse_header()

    _tokenizer_metadata_cache: dict | None = None

    def tokenizer_metadata(self) -> dict:
        """Tokenizer KV pairs (``tokenizer.ggml.*``, ``chat_template``).

        Parsed lazily in a separate header pass so the main metadata
        capture (model dims) is unchanged.  Results are cached.
        """
        if self._tokenizer_metadata_cache is not None:
            return self._tokenizer_metadata_cache
        result: dict[str, object] = {}
        with self._path.open("rb") as handle:
            reader = _Reader(handle)
            if reader.read(4) != b"GGUF":
                raise ValueError("missing GGUF magic")
            reader.u32()  # version
            reader.u64()  # tensor count
            kv_count = reader.u64()
            for _ in range(kv_count):
                key = reader.string()
                value_type = reader.u32()
                capture = key.startswith(
                    "tokenizer.ggml."
                ) or key == "chat_template"
                if capture and value_type in _KV_SCALAR_FORMATS:
                    fmt, size = _KV_SCALAR_FORMATS[value_type]
                    (result[key],) = struct.unpack(fmt, reader.read(size))
                elif capture and value_type == 8:
                    result[key] = reader.string()
                elif capture and value_type == 9:
                    elem_type = reader.u32()
                    count = reader.u64()
                    if elem_type == 8:
                        result[key] = [
                            reader.string() for _ in range(count)
                        ]
                    elif elem_type in _KV_SCALAR_FORMATS:
                        fmt, size = _KV_SCALAR_FORMATS[elem_type]
                        result[key] = [
                            struct.unpack(fmt, reader.read(size))[0]
                            for _ in range(count)
                        ]
                    else:
                        raise ValueError(
                            f"unsupported tokenizer array element type "
                            f"{elem_type} for {key!r}"
                        )
                else:
                    reader.skip_value(value_type)
        self._tokenizer_metadata_cache = result
        return result

    def _get_memmap(self):
        if self._memmap is None:
            self._memmap = np.memmap(
                self._path, dtype=np.uint8, mode="r"
            )
        return self._memmap

    def _parse_header(self) -> None:
        with self._path.open("rb") as handle:
            reader = _Reader(handle)
            if reader.read(4) != b"GGUF":
                raise ValueError("missing GGUF magic")
            version = reader.u32()
            if version not in (2, 3):
                raise ValueError(
                    f"unsupported GGUF version {version} (expected 2 or 3)"
                )
            tensor_count = reader.u64()
            kv_count = reader.u64()

            alignment = 32
            for _ in range(kv_count):
                key = reader.string()
                value_type = reader.u32()
                capture = key.startswith(
                    "inkling2_loop."
                ) or key in ("general.alignment", "general.architecture")
                if capture and value_type in _KV_SCALAR_FORMATS:
                    fmt, size = _KV_SCALAR_FORMATS[value_type]
                    (value,) = struct.unpack(fmt, reader.read(size))
                    self.metadata[key] = value
                    if key == "general.alignment":
                        alignment = int(value)
                elif capture and value_type == 8:
                    self.metadata[key] = reader.string()
                elif capture and value_type == 9:
                    elem_type = reader.u32()
                    count = reader.u64()
                    if elem_type == 8:
                        self.metadata[key] = [
                            reader.string() for _ in range(count)
                        ]
                    elif elem_type in _KV_SCALAR_FORMATS:
                        fmt, size = _KV_SCALAR_FORMATS[elem_type]
                        self.metadata[key] = [
                            struct.unpack(fmt, reader.read(size))[0]
                            for _ in range(count)
                        ]
                    else:
                        raise ValueError(
                            f"unsupported GGUF array element type {elem_type}"
                        )
                else:
                    reader.skip_value(value_type)

            for _ in range(tensor_count):
                name = reader.string()
                n_dims = reader.u32()
                dims = tuple(reader.u64() for _ in range(n_dims))
                type_id = reader.u32()
                offset = reader.u64()
                self._records[name] = _TensorRecord(
                    name=name, dims=dims, type_id=type_id, offset=offset
                )

            self._data_start = _align_up(handle.tell(), alignment)

    @property
    def tensor_names(self) -> list[str]:
        return list(self._records.keys())

    def has(self, name: str) -> bool:
        return name in self._records

    def tensor_shape(self, name: str) -> tuple[int, ...]:
        return self._record(name).shape

    def _record(self, name: str) -> _TensorRecord:
        try:
            return self._records[name]
        except KeyError as exc:
            raise KeyError(f"tensor {name!r} not in checkpoint") from exc

    def tensor_type_id(self, name: str) -> int:
        """GGML type id of tensor ``name`` (8 = Q8_0, 12-14 = K-quants)."""
        return self._record(name).type_id

    def tensor(self, name: str) -> torch.Tensor:
        """Load one tensor (Q8_0/K-quants dequantized to FP32), cached."""
        if name in self._cache:
            return self._cache[name]
        result = self._load_full_tensor(self._record(name))
        self._cache[name] = result
        return result

    def tensor_outer_slice(
        self, name: str, start: int, stop: int
    ) -> torch.Tensor:
        """Load rows ``[start, stop)`` of the outermost dimension only.

        Used for embedding rows and individual experts without
        dequantizing whole 3-D expert tensors.
        """
        record = self._record(name)
        shape = record.shape
        if len(shape) == 0:
            raise ValueError(f"tensor {name!r} is scalar, cannot slice")
        if not (0 <= start < stop <= shape[0]):
            raise ValueError(
                f"slice [{start}, {stop}) out of range for {name!r} "
                f"with outermost dim {shape[0]}"
            )
        per_outer = 1
        for dim in shape[1:]:
            per_outer *= dim
        slice_shape = (stop - start, *shape[1:])
        slice_count = per_outer * (stop - start)
        return self._load_range(record, start * per_outer, slice_count, slice_shape)

    def q8_matrix(
        self, name: str, outer_start: int = 0, outer_stop: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw Q8_0 blocks for rows [outer_start, outer_stop) of a tensor.

        Returns ``(scales fp16 [rows, blocks], quants int8 [rows, blocks,
        32])`` on CPU, without dequantizing -- the split form consumed
        by `kernels.q8_gemv`.  For 3-D expert tensors the outer range
        selects experts.
        """
        record = self._record(name)
        if record.type_id != 8:
            raise ValueError(f"tensor {name!r} is not Q8_0")
        shape = record.shape
        if len(shape) < 2:
            raise ValueError(f"tensor {name!r} must be at least 2-D for Q8_0")
        per_outer = 1
        for dim in shape[1:]:
            per_outer *= dim
        if per_outer % 32 != 0:
            raise ValueError(
                f"Q8_0 inner size {per_outer} for {name!r} is not "
                "divisible by 32"
            )
        if outer_stop is None:
            outer_stop = shape[0]
        if not (0 <= outer_start < outer_stop <= shape[0]):
            raise ValueError(
                f"outer range [{outer_start}, {outer_stop}) invalid for "
                f"{name!r} with {shape[0]} outer entries"
            )
        blocks_per_outer = per_outer // 32
        rows = outer_stop - outer_start
        raw = self._read_bytes(
            record,
            (outer_start * blocks_per_outer) * 34,
            rows * blocks_per_outer * 34,
        )
        blocked = (
            np.frombuffer(raw, dtype=np.uint8)
            .reshape(rows, blocks_per_outer, 34)
            .copy()
        )
        scales = torch.from_numpy(
            np.ascontiguousarray(blocked[:, :, :2])
            .view(np.float16)
            .reshape(rows, blocks_per_outer)
            .copy()
        )
        quants = torch.from_numpy(
            np.ascontiguousarray(blocked[:, :, 2:]).view(np.int8)
        )
        return scales, quants

    def q8_expert_blocks(
        self, name: str, expert: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw Q8 blocks for one expert of a 3-D Q8_0 tensor, via memmap.

        Returns ``(scales [out, blocks] FP16, quants [out, blocks, 32]
        int8)`` as CPU tensors sharing the memory-mapped file (no
        read/dequantize copy until the caller moves them to device).
        """
        record = self._record(name)
        if record.type_id != 8:
            raise ValueError(f"tensor {name!r} is not Q8_0")
        shape = record.shape
        if len(shape) != 3:
            raise ValueError(
                f"q8_expert_blocks requires a 3-D tensor, got {shape}"
            )
        if not (0 <= expert < shape[0]):
            raise ValueError(
                f"expert {expert} out of range for {name!r} "
                f"with {shape[0]} experts"
            )
        per_expert_elems = shape[1] * shape[2]
        if per_expert_elems % 32 != 0:
            raise ValueError("expert element count must be divisible by 32")
        blocks_per_outer = shape[2] // 32
        byte_start = (
            self._data_start
            + record.offset
            + expert * blocks_per_outer * shape[1] * 34
        )
        byte_count = shape[1] * blocks_per_outer * 34
        raw = self._get_memmap()[byte_start : byte_start + byte_count]
        blocked = np.asarray(raw).reshape(shape[1], blocks_per_outer, 34)
        scales = torch.from_numpy(
            np.ascontiguousarray(blocked[:, :, :2])
            .view(np.float16)
            .reshape(shape[1], blocks_per_outer)
            .copy()
        )
        quants = torch.from_numpy(
            np.ascontiguousarray(blocked[:, :, 2:])
            .view(np.int8)
            .reshape(shape[1], blocks_per_outer, 32)
            .copy()
        )
        return scales, quants

    def q4k_expert_blocks(
        self, name: str, expert: int
    ) -> tuple[torch.Tensor, ...]:
        """Decoded Q4_K blocks for one expert of a 3-D tensor (CPU).

        Returns ``(qs, sc, mn, d, dmin)``:

        * ``qs`` [out, blocks, 128] uint8 -- packed 4-bit quants in
          llama.cpp order (per 32-byte chunk: low nibbles are sub-block
          2c, high nibbles 2c+1);
        * ``sc``/``mn`` [out, blocks, 8] uint8 -- the 6-bit sub-block
          scales and mins (``get_scale_min_k4`` unpacked);
        * ``d``/``dmin`` [out, blocks] float16 -- super-block scale and
          min scale.

        The weight of element ``l`` of sub-block ``s`` is
        ``d * sc[s] * q - dmin * mn[s]`` with ``q`` the 4-bit value.
        """
        record = self._record(name)
        if record.type_id != 12:
            raise ValueError(f"tensor {name!r} is not Q4_K")
        shape = record.shape
        if len(shape) != 3:
            raise ValueError(
                f"q4k_expert_blocks requires a 3-D tensor, got {shape}"
            )
        if shape[2] % _QK_K != 0:
            raise ValueError(
                f"expert inner size {shape[2]} is not divisible by {_QK_K}"
            )
        if not (0 <= expert < shape[0]):
            raise ValueError(
                f"expert {expert} out of range for {name!r} "
                f"with {shape[0]} experts"
            )
        blocks_per_outer = shape[2] // _QK_K
        byte_start = (
            self._data_start
            + record.offset
            + expert * shape[1] * blocks_per_outer * 144
        )
        byte_count = shape[1] * blocks_per_outer * 144
        raw = self._get_memmap()[byte_start : byte_start + byte_count]
        blocked = np.asarray(raw).reshape(shape[1], blocks_per_outer, 144)
        return _split_q4k_blocks(blocked)

    def q4k_matrix(
        self, name: str, outer_start: int = 0, outer_stop: int | None = None
    ) -> tuple[torch.Tensor, ...]:
        """Decoded Q4_K blocks for rows [outer_start, outer_stop).

        Returns ``(qs, sc, mn, d, dmin)`` in the same split form as
        ``q4k_expert_blocks`` but with ``rows`` in place of experts:
        ``qs`` [rows, blocks, 128] uint8, ``sc``/``mn`` [rows, blocks, 8]
        uint8, ``d``/``dmin`` [rows, blocks] float16, where
        ``blocks = (elements per row) // 256``.
        """
        record = self._record(name)
        if record.type_id != 12:
            raise ValueError(f"tensor {name!r} is not Q4_K")
        shape = record.shape
        if len(shape) < 2:
            raise ValueError(f"tensor {name!r} must be at least 2-D")
        per_outer = 1
        for dim in shape[1:]:
            per_outer *= dim
        if per_outer % _QK_K != 0:
            raise ValueError(
                f"Q4_K inner size {per_outer} for {name!r} is not "
                f"divisible by {_QK_K}"
            )
        if outer_stop is None:
            outer_stop = shape[0]
        if not (0 <= outer_start < outer_stop <= shape[0]):
            raise ValueError(
                f"outer range [{outer_start}, {outer_stop}) invalid for "
                f"{name!r} with {shape[0]} outer entries"
            )
        blocks_per_outer = per_outer // _QK_K
        rows = outer_stop - outer_start
        byte_start = (
            self._data_start
            + record.offset
            + outer_start * blocks_per_outer * 144
        )
        byte_count = rows * blocks_per_outer * 144
        raw = self._get_memmap()[byte_start : byte_start + byte_count]
        blocked = np.asarray(raw).reshape(rows, blocks_per_outer, 144)
        return _split_q4k_blocks(blocked)

    def q5_0_expert_blocks(
        self, name: str, expert: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Raw Q5_0 blocks for one expert of a 3-D tensor (CPU).

        Returns ``(qs [out, blocks, 16] uint8, qh [out, blocks] uint32,
        d [out, blocks] float16)``.  Value ``j`` of a 32-block is
        ``(((qs[j % 16] >> (4 * (j // 16))) & 0xF) | high_bit(j)) - 16) * d``
        with ``high_bit`` from ``qh`` bit ``j``.
        """
        blocked = self._q5_0_blocked(name, expert)
        rows = blocked.shape[0]
        blocks = blocked.shape[1]
        return (
            torch.from_numpy(np.ascontiguousarray(blocked[:, :, 6:22])),
            torch.from_numpy(
                np.frombuffer(blocked[:, :, 2:6].tobytes(), dtype=np.uint32)
                .reshape(rows, blocks)
                .copy()
            ),
            torch.from_numpy(
                np.ascontiguousarray(blocked[:, :, 0:2])
                .view(np.float16)
                .reshape(rows, blocks)
                .copy()
            ),
        )

    def _q5_0_blocked(self, name: str, expert: int) -> np.ndarray:
        record = self._record(name)
        if record.type_id != 6:
            raise ValueError(f"tensor {name!r} is not Q5_0")
        shape = record.shape
        if len(shape) != 3:
            raise ValueError(
                f"Q5_0 expert access requires a 3-D tensor, got {shape}"
            )
        if not (0 <= expert < shape[0]):
            raise ValueError(
                f"expert {expert} out of range for {name!r} "
                f"with {shape[0]} experts"
            )
        blocks_per_outer = shape[2] // 32
        byte_start = (
            self._data_start
            + record.offset
            + expert * shape[1] * blocks_per_outer * 22
        )
        byte_count = shape[1] * blocks_per_outer * 22
        raw = self._get_memmap()[byte_start : byte_start + byte_count]
        return np.asarray(raw).reshape(shape[1], blocks_per_outer, 22)

    def q5_0_expert_blocks_as_q8(
        self, name: str, expert: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Q5_0 expert blocks re-expressed as Q8_0, exactly.

        A Q5_0 value is ``q5 * d`` with ``q5`` an integer in [-16, 15] and
        ``d`` the fp16 block scale -- so the same block is Q8_0 with
        ``scale = d`` and ``quant = q5`` (int8), no rounding added.  Lets
        the Q8 expert kernels consume Q5_0 tensors unchanged.

        Returns ``(scales [out, blocks] FP16, quants [out, blocks, 32]
        int8)`` on CPU.
        """
        blocked = self._q5_0_blocked(name, expert)
        rows, blocks = blocked.shape[0], blocked.shape[1]

        scales = (
            np.ascontiguousarray(blocked[:, :, :2])
            .view(np.float16)
            .reshape(rows, blocks)
            .copy()
        )
        high = np.ascontiguousarray(blocked[:, :, 2:6]).view(np.uint32)
        high = high.reshape(rows, blocks)
        quants = blocked[:, :, 6:22].astype(np.int32)
        j = np.arange(16, dtype=np.uint32)
        xh0 = (((high[:, :, None] >> j) & 1) << 4).astype(np.int32)
        xh1 = (((high[:, :, None] >> (j + 16)) & 1) << 4).astype(np.int32)
        low = ((quants & 0x0F) | xh0) - 16
        upp = ((quants >> 4) | xh1) - 16
        values = np.empty((rows, blocks, 32), dtype=np.int8)
        values[:, :, :16] = low
        values[:, :, 16:] = upp
        return (
            torch.from_numpy(scales),
            torch.from_numpy(values),
        )

    def q6k_head_blocks(
        self, name: str, outer_start: int = 0, outer_stop: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Repacked Q6_K blocks for the output-head GEMV.

        Q6_K stores 256 values per super-block as packed nibbles plus 2-bit
        highs, with 16 scale groups of 16 values each.  The GEMV wants
        element order, so this unpacks to

        * ``qv`` [rows, blocks, 256] uint8 -- the raw 6-bit value (0..63,
          not yet biased by 32);
        * ``s`` [rows, blocks, 16] FP32 -- ``d * scale`` per 16-value group.

        Then ``weight[i] = (qv[i] - 32) * s[i // 16]``.
        """
        record = self._record(name)
        if record.type_id != 14:
            raise ValueError(f"tensor {name!r} is not Q6_K")
        shape = record.shape
        per_outer = 1
        for dim in shape[1:]:
            per_outer *= dim
        if per_outer % _QK_K != 0:
            raise ValueError(
                f"Q6_K inner size {per_outer} for {name!r} is not "
                f"divisible by {_QK_K}"
            )
        if outer_stop is None:
            outer_stop = shape[0]
        blocks_per_outer = per_outer // _QK_K
        rows = outer_stop - outer_start
        raw = self._read_bytes(
            record,
            outer_start * blocks_per_outer * 210,
            rows * blocks_per_outer * 210,
        )
        blocked = np.frombuffer(raw, dtype=np.uint8).reshape(
            rows, blocks_per_outer, 210
        )
        ql = blocked[:, :, 0:128]
        qh = blocked[:, :, 128:192]
        sc = (
            np.frombuffer(blocked[:, :, 192:208].tobytes(), dtype=np.int8)
            .reshape(rows, blocks_per_outer, 16)
            .astype(np.float32)
        )
        d = (
            np.ascontiguousarray(blocked[:, :, 208:210])
            .view(np.float16)
            .reshape(rows, blocks_per_outer)
            .astype(np.float32)
        )
        qv = np.empty((rows, blocks_per_outer, _QK_K), dtype=np.uint8)
        for half in range(2):
            ql_h = ql[:, :, half * 64 : (half + 1) * 64]
            qh_h = qh[:, :, half * 32 : (half + 1) * 32]
            q1 = (ql_h[:, :, :32] & 0x0F) | ((qh_h & 0x03) << 4)
            q2 = (ql_h[:, :, 32:] & 0x0F) | (((qh_h >> 2) & 0x03) << 4)
            q3 = (ql_h[:, :, :32] >> 4) | (((qh_h >> 4) & 0x03) << 4)
            q4 = (ql_h[:, :, 32:] >> 4) | (((qh_h >> 6) & 0x03) << 4)
            for k, q in enumerate((q1, q2, q3, q4)):
                qv[
                    :, :, half * 128 + k * 32 : half * 128 + (k + 1) * 32
                ] = q
        scales = d[:, :, None] * sc
        return (
            torch.from_numpy(qv),
            torch.from_numpy(scales),
        )

    def _load_full_tensor(self, record: _TensorRecord) -> torch.Tensor:
        return self._load_range(record, 0, record.num_elements, record.shape)

    def _load_range(
        self,
        record: _TensorRecord,
        elem_start: int,
        count: int,
        out_shape: tuple[int, ...],
    ) -> torch.Tensor:
        if record.type_id == 0:  # F32
            raw = self._read_bytes(record, elem_start * 4, count * 4)
            return torch.from_numpy(
                np.frombuffer(raw, dtype=np.float32)
                .reshape(out_shape)
                .copy()
            )
        if record.type_id == 30:  # BF16
            raw = self._read_bytes(record, elem_start * 2, count * 2)
            return torch.from_numpy(
                np.frombuffer(raw, dtype=np.uint16)
                .reshape(out_shape)
                .copy()
            ).view(torch.bfloat16)
        if record.type_id == 1:  # F16
            raw = self._read_bytes(record, elem_start * 2, count * 2)
            return torch.from_numpy(
                np.frombuffer(raw, dtype=np.float16)
                .reshape(out_shape)
                .copy()
            )
        if record.type_id == 8:  # Q8_0
            if elem_start % 32 != 0:
                raise ValueError(
                    "Q8_0 slice start must be block-aligned (multiple of 32)"
                )
            raw = self._read_bytes(
                record, (elem_start // 32) * 34, (count // 32) * 34
            )
            return _dequantize_q8_0(raw, out_shape)
        if record.type_id == 6:  # Q5_0
            if elem_start % 32 != 0 or count % 32 != 0:
                raise ValueError(
                    "Q5_0 slice start/count must be block-aligned "
                    "(multiple of 32)"
                )
            raw = self._read_bytes(
                record, (elem_start // 32) * 22, (count // 32) * 22
            )
            return _dequantize_q5_0(raw, out_shape)
        if record.type_id in _K_QUANT_TYPES:  # Q4_K / Q5_K / Q6_K
            block_bytes, dequantize = _K_QUANT_TYPES[record.type_id]
            if elem_start % _QK_K != 0 or count % _QK_K != 0:
                raise ValueError(
                    "K-quant slice start/count must be block-aligned "
                    "(multiple of 256)"
                )
            raw = self._read_bytes(
                record,
                (elem_start // _QK_K) * block_bytes,
                (count // _QK_K) * block_bytes,
            )
            return dequantize(raw, out_shape)
        raise ValueError(
            f"unsupported tensor type "
            f"{_GGML_TYPE_NAMES.get(record.type_id, record.type_id)} "
            f"for {record.name!r}"
        )

    def _read_bytes(
        self, record: _TensorRecord, byte_offset: int, size: int
    ) -> bytes:
        with self._path.open("rb") as handle:
            handle.seek(self._data_start + record.offset + byte_offset)
            data = handle.read(size)
        if len(data) != size:
            raise ValueError(f"truncated data for tensor {record.name!r}")
        return data


def load_core_msg_queries(loader: GGUFLoader) -> torch.Tensor:
    """Stack per-layer ``loop_msg_query`` tensors into ``[12, 4, 2304]``.

    Row order (q, k, v, ffn) is the llama.cpp converter's packing,
    verified against conversion/inkling2.py and docs in
    docs/checkpoint_mapping.md; conversion goes through the declared
    layout machinery rather than assuming concatenation.
    """
    per_layer = []
    for layer_idx in range(CONTRACT.core_start, CONTRACT.core_end):
        tensor = loader.tensor(f"blk.{layer_idx}.loop_msg_query.weight")
        if tuple(tensor.shape) != (4, _HIDDEN_SIZE):
            raise ValueError(
                f"blk.{layer_idx}.loop_msg_query.weight must have shape "
                f"[4, {_HIDDEN_SIZE}], received {tuple(tensor.shape)}"
            )
        per_layer.append(tensor.float())
    stacked = torch.stack(per_layer, dim=0)
    return convert_raw_queries(
        {"stacked_loop_msg_query": stacked},
        [
            RawQueryLayout(
                "stacked_loop_msg_query",
                (
                    CrossPassStream.Q,
                    CrossPassStream.K,
                    CrossPassStream.V,
                    CrossPassStream.MOE,
                ),
            )
        ],
    )


def load_gate_weights(loader: GGUFLoader, layer_idx: int) -> dict:
    """Per-stream (P, F, G) gate weights for one core layer, as stored."""
    if not (CONTRACT.core_start <= layer_idx < CONTRACT.core_end):
        raise ValueError(
            f"layer {layer_idx} is not a core layer "
            f"[{CONTRACT.core_start}, {CONTRACT.core_end})"
        )
    streams = {
        "Q": "q",
        "K": "k",
        "V": "v",
        "MOE": "ffn",
    }
    gates = {}
    for stream_name, prefix in streams.items():
        down = loader.tensor(f"blk.{layer_idx}.loop_{prefix}_ctrl_down.weight")
        forget = loader.tensor(
            f"blk.{layer_idx}.loop_{prefix}_ctrl_forget.weight"
        )
        gain = loader.tensor(f"blk.{layer_idx}.loop_{prefix}_ctrl_gain.weight")
        expected = (
            (_GATE_RANK, _GATE_DOWN_WIDTH),
            (_HIDDEN_SIZE, _GATE_RANK),
            (_HIDDEN_SIZE, _GATE_RANK),
        )
        for label, tensor, shape in zip(
            ("down", "forget", "gain"), (down, forget, gain), expected
        ):
            if tuple(tensor.shape) != shape:
                raise ValueError(
                    f"blk.{layer_idx}.loop_{prefix}_ctrl_{label} must have "
                    f"shape {shape}, received {tuple(tensor.shape)}"
                )
        gates[stream_name] = (down, forget, gain)
    return gates


__all__ = [
    "GGUFLoader",
    "load_core_msg_queries",
    "load_gate_weights",
]
