"""Tests for checkpoint header inspection (synthetic files only).

No real weights are involved: both files are minimal synthetic headers
built byte-for-byte in the test, exercising the safetensors and GGUF
parsers plus magic-based dispatch.
"""

from __future__ import annotations

import json
import struct

import pytest

from reference.checkpoint_inspect import (
    find_query_tensors,
    format_report,
    inspect_checkpoint,
    inspect_gguf_header,
    inspect_safetensors_header,
)


def _write_safetensors(path):
    header = {
        "__metadata__": {"format": "pt"},
        "middle_cycle_cross_pass_queries": {
            "dtype": "F32",
            "shape": [12, 2, 2304],
            "data_offsets": [0, 8],
        },
        "middle_cycle_cross_pass_kv_queries": {
            "dtype": "F32",
            "shape": [12, 2, 2304],
            "data_offsets": [8, 16],
        },
        "some_weight": {
            "dtype": "BF16",
            "shape": [64, 4608],
            "data_offsets": [16, 24],
        },
    }
    header_bytes = json.dumps(header).encode("utf-8")
    # Pad to an 8-byte boundary like real safetensors writers.
    padding = (-len(header_bytes)) % 8
    header_bytes = header_bytes + b" " * padding
    path.write_bytes(
        struct.pack("<Q", len(header_bytes)) + header_bytes + b"\x00" * 24
    )
    return path


def _gguf_string(text):
    encoded = text.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _write_gguf(path, version=3):
    out = b"GGUF"
    out += struct.pack("<I", version)
    out += struct.pack("<Q", 2)  # tensor_count
    out += struct.pack("<Q", 1)  # metadata_kv_count
    # One metadata KV: general.name = "synthetic"
    out += _gguf_string("general.name")
    out += struct.pack("<I", 8)  # STRING
    out += _gguf_string("synthetic")
    # Tensor 1: queries, pytorch shape [12, 2, 2304] stored dims reversed.
    out += _gguf_string("middle_cycle_cross_pass_queries")
    out += struct.pack("<I", 3)
    out += struct.pack("<QQQ", 2304, 2, 12)
    out += struct.pack("<I", 8)  # Q8_0
    out += struct.pack("<Q", 0)
    # Tensor 2: unrelated weight, shape [64, 4608] stored reversed.
    out += _gguf_string("some_weight")
    out += struct.pack("<I", 2)
    out += struct.pack("<QQ", 4608, 64)
    out += struct.pack("<I", 30)  # BF16
    out += struct.pack("<Q", 4096)
    path.write_bytes(out)
    return path


def test_inspect_safetensors_header(tmp_path):
    path = _write_safetensors(tmp_path / "model.safetensors")
    infos = inspect_safetensors_header(path)

    by_name = {info.name: info for info in infos}
    assert set(by_name) == {
        "middle_cycle_cross_pass_queries",
        "middle_cycle_cross_pass_kv_queries",
        "some_weight",
    }
    assert by_name["middle_cycle_cross_pass_queries"].shape == (12, 2, 2304)
    assert by_name["middle_cycle_cross_pass_queries"].dtype == "F32"
    assert by_name["some_weight"].shape == (64, 4608)
    assert by_name["some_weight"].dtype == "BF16"


def test_inspect_gguf_header(tmp_path):
    path = _write_gguf(tmp_path / "model.gguf")
    infos = inspect_gguf_header(path)

    by_name = {info.name: info for info in infos}
    queries = by_name["middle_cycle_cross_pass_queries"]
    assert queries.shape == (12, 2, 2304)
    assert queries.raw_dims == (2304, 2, 12)
    assert queries.dtype == "Q8_0"
    assert by_name["some_weight"].dtype == "BF16"


def test_inspect_checkpoint_dispatches_by_magic(tmp_path):
    # Deliberately misleading extensions: dispatch must use magic bytes.
    safetensors_path = _write_safetensors(tmp_path / "actually.gguf")
    gguf_path = _write_gguf(tmp_path / "actually.safetensors")

    safe_infos = inspect_checkpoint(safetensors_path)
    gguf_infos = inspect_checkpoint(gguf_path)

    assert {i.name for i in safe_infos} == {
        "middle_cycle_cross_pass_queries",
        "middle_cycle_cross_pass_kv_queries",
        "some_weight",
    }
    assert {i.name for i in gguf_infos} == {
        "middle_cycle_cross_pass_queries",
        "some_weight",
    }
    assert gguf_infos[0].dtype == "Q8_0"


def test_find_query_tensors_matches_gguf_loop_msg_query(tmp_path):
    path = _write_gguf(tmp_path / "model.gguf")
    infos = inspect_checkpoint(path)
    found = find_query_tensors(infos)
    assert [info.name for info in found] == [
        "middle_cycle_cross_pass_queries"
    ]


def test_find_query_tensors_and_report(tmp_path):
    path = _write_safetensors(tmp_path / "model.safetensors")
    infos = inspect_checkpoint(path)

    found = find_query_tensors(infos)
    assert [info.name for info in found] == [
        "middle_cycle_cross_pass_queries",
        "middle_cycle_cross_pass_kv_queries",
    ]

    report = format_report(infos)
    assert "cross-pass query candidates: 2" in report
    assert "middle_cycle_cross_pass_kv_queries" in report


def test_gguf_unsupported_version_rejected(tmp_path):
    path = _write_gguf(tmp_path / "old.gguf", version=1)
    with pytest.raises(ValueError, match="unsupported GGUF version"):
        inspect_gguf_header(path)


def test_inspect_truncated_safetensors_rejected(tmp_path):
    path = tmp_path / "bad.safetensors"
    path.write_bytes(struct.pack("<Q", 100) + b"{}")
    with pytest.raises(ValueError):
        inspect_safetensors_header(path)
