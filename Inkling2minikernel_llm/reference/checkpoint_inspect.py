"""Checkpoint tensor inspection without loading weights.

Parses only the *headers* of safetensors and GGUF checkpoints (streaming
reads, no tensor data), listing tensor names, shapes and dtypes.  Built
so the query-mapping verification gate can be closed the moment real
Inkling 2 Mini weights arrive: run

    python -m reference.checkpoint_inspect <path-to-checkpoint>

and it prints every tensor plus the cross-pass query candidates.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    dtype: str
    # GGUF stores dims innermost-first; kept for transparency.
    raw_dims: tuple[int, ...] | None = None


# ---------------------------------------------------------------------------
# safetensors: [u64 header_len][JSON header][tensor bytes...]
# ---------------------------------------------------------------------------


def inspect_safetensors_header(path) -> list[TensorInfo]:
    path = Path(path)
    with path.open("rb") as handle:
        header_len_bytes = handle.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError("file too small for a safetensors header")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        header_bytes = handle.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError("truncated safetensors header")

    header = json.loads(header_bytes.decode("utf-8"))
    infos: list[TensorInfo] = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        infos.append(
            TensorInfo(
                name=name,
                shape=tuple(int(d) for d in entry["shape"]),
                dtype=str(entry["dtype"]),
            )
        )
    return infos


# ---------------------------------------------------------------------------
# GGUF (versions 2 and 3): magic, version, tensor_count, kv_count, KVs,
# then tensor infos (name, dims reversed, ggml type, offset).
# ---------------------------------------------------------------------------

_GGML_TYPE_NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    30: "BF16",
}

# GGUF metadata value types and their fixed sizes (excluding string/array).
_KV_TYPE_SIZES = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


class _Reader:
    def __init__(self, handle):
        self._handle = handle

    def read(self, size: int) -> bytes:
        data = self._handle.read(size)
        if len(data) != size:
            raise ValueError("truncated GGUF file")
        return data

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def string(self) -> str:
        length = self.u64()
        return self.read(length).decode("utf-8")

    def skip_value(self, value_type: int) -> None:
        if value_type == 8:  # STRING
            self.string()
        elif value_type == 9:  # ARRAY
            elem_type = self.u32()
            count = self.u64()
            if elem_type == 8:
                for _ in range(count):
                    self.string()
            elif elem_type == 9:
                raise ValueError("nested GGUF arrays are not supported")
            else:
                size = _KV_TYPE_SIZES.get(elem_type)
                if size is None:
                    raise ValueError(
                        f"unknown GGUF array element type {elem_type}"
                    )
                self.read(size * count)
        else:
            size = _KV_TYPE_SIZES.get(value_type)
            if size is None:
                raise ValueError(
                    f"unknown GGUF metadata value type {value_type}"
                )
            self.read(size)


def inspect_gguf_header(path) -> list[TensorInfo]:
    path = Path(path)
    with path.open("rb") as handle:
        reader = _Reader(handle)
        magic = reader.read(4)
        if magic != b"GGUF":
            raise ValueError("missing GGUF magic")
        version = reader.u32()
        if version not in (2, 3):
            raise ValueError(
                f"unsupported GGUF version {version} (expected 2 or 3)"
            )
        tensor_count = reader.u64()
        kv_count = reader.u64()

        for _ in range(kv_count):
            reader.string()
            reader.skip_value(reader.u32())

        infos: list[TensorInfo] = []
        for _ in range(tensor_count):
            name = reader.string()
            n_dims = reader.u32()
            dims = tuple(reader.u64() for _ in range(n_dims))
            type_id = reader.u32()
            reader.u64()  # offset (not needed for inspection)
            infos.append(
                TensorInfo(
                    name=name,
                    shape=tuple(reversed(dims)),
                    dtype=_GGML_TYPE_NAMES.get(type_id, f"TYPE_{type_id}"),
                    raw_dims=dims,
                )
            )
    return infos


def inspect_checkpoint(path) -> list[TensorInfo]:
    """Inspect a checkpoint by magic bytes, regardless of extension."""
    path = Path(path)
    with path.open("rb") as handle:
        magic = handle.read(4)
    if magic == b"GGUF":
        return inspect_gguf_header(path)
    return inspect_safetensors_header(path)


def find_query_tensors(infos) -> list[TensorInfo]:
    """Cross-pass query candidate tensors by name (substring, case-folded).

    Matches both the reported HF names (``middle_cycle_cross_pass_*``)
    and the GGUF/llama.cpp name (``blk.N.loop_msg_query.weight``).
    """
    return [
        info
        for info in infos
        if (
            "cross_pass" in info.name.lower()
            and "quer" in info.name.lower()
        )
        or "loop_msg_query" in info.name.lower()
    ]


def format_report(infos) -> str:
    lines = [f"{len(infos)} tensors"]
    for info in infos:
        suffix = (
            f" raw_dims={info.raw_dims}" if info.raw_dims is not None else ""
        )
        lines.append(
            f"{info.name:60s} shape={info.shape} dtype={info.dtype}{suffix}"
        )
    query_infos = find_query_tensors(infos)
    lines.append("")
    lines.append(
        f"cross-pass query candidates: {len(query_infos)}"
    )
    for info in query_infos:
        lines.append(
            f"  {info.name} shape={info.shape} dtype={info.dtype}"
        )
    return "\n".join(lines)


def main() -> None:
    import sys

    if len(sys.argv) != 2:
        raise SystemExit(
            "usage: python -m reference.checkpoint_inspect <checkpoint>"
        )
    infos = inspect_checkpoint(sys.argv[1])
    print(format_report(infos))


if __name__ == "__main__":
    main()


__all__ = [
    "TensorInfo",
    "find_query_tensors",
    "format_report",
    "inspect_checkpoint",
    "inspect_gguf_header",
    "inspect_safetensors_header",
]
