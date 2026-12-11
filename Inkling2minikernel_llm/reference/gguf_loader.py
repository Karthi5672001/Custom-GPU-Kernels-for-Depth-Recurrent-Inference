"""GGUF tensor loader (headers + on-demand tensor reads).

Reads tensor data by offset without loading the whole checkpoint:
F32/BF16/F16 tensors are returned as stored; Q8_0 tensors are
dequantized to FP32 (32-element blocks: fp16 scale + int8 values).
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


class GGUFLoader:
    """Random-access GGUF tensor reader (header parsed once)."""

    def __init__(self, path):
        self._path = Path(path)
        self._records: dict[str, _TensorRecord] = {}
        self._data_start = 0
        self._parse_header()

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
                if key == "general.alignment" and value_type in _KV_SCALAR_FORMATS:
                    fmt, size = _KV_SCALAR_FORMATS[value_type]
                    (alignment,) = struct.unpack(fmt, reader.read(size))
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

    def tensor(self, name: str) -> torch.Tensor:
        """Load one tensor (Q8_0 dequantized to FP32)."""
        record = self._record(name)
        shape = record.shape
        count = record.num_elements

        if record.type_id == 0:  # F32
            raw = self._read_bytes(record, count * 4)
            return torch.from_numpy(
                np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            )
        if record.type_id == 30:  # BF16
            raw = self._read_bytes(record, count * 2)
            return torch.from_numpy(
                np.frombuffer(raw, dtype=np.uint16)
                .view(np.uint16)
                .reshape(shape)
                .copy()
            ).view(torch.bfloat16)
        if record.type_id == 1:  # F16
            raw = self._read_bytes(record, count * 2)
            return torch.from_numpy(
                np.frombuffer(raw, dtype=np.float16).reshape(shape).copy()
            )
        if record.type_id == 8:  # Q8_0
            raw = self._read_bytes(record, (count // 32) * 34)
            return _dequantize_q8_0(raw, shape)
        raise ValueError(
            f"unsupported tensor type {_GGML_TYPE_NAMES.get(record.type_id, record.type_id)} "
            f"for {name!r}"
        )

    def _read_bytes(self, record: _TensorRecord, size: int) -> bytes:
        with self._path.open("rb") as handle:
            handle.seek(self._data_start + record.offset)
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
