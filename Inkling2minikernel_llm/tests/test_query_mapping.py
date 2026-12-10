"""Tests for checkpoint query-order conversion (contractual mapping).

No real checkpoint exists in this repo, so every raw layout used here is a
clearly synthetic declaration.  The tests prove the conversion mechanics:
streams are placed by declared ``CrossPassStream`` index (never by assumed
concatenation), shapes are validated, and the core-local <-> physical
layer mapping is exact.  The mapping itself remains
CONTRACTUAL, NOT CHECKPOINT-VERIFIED.
"""

from __future__ import annotations

import pytest
import torch

from loop.contract import CONTRACT, CrossPassStream
from reference.query_mapping import (
    CHECKPOINT_MAPPING_STATUS,
    INTERNAL_QUERY_SHAPE,
    RAW_QUERY_TENSOR_NAMES,
    RawQueryLayout,
    convert_raw_queries,
    core_local_to_physical_layer,
    physical_to_core_local_layer,
    queries_for_visit,
)

D = CONTRACT.hidden_size


def _marked_raw(num_layers, stream_markers):
    """Rank-3 raw tensor whose [layer, slot] slice is a constant marker."""
    tensor = torch.empty(
        (num_layers, len(stream_markers), D),
        dtype=torch.float32,
    )
    for layer in range(num_layers):
        for slot, marker in enumerate(stream_markers):
            tensor[layer, slot] = float(marker) * 1000.0 + float(layer)
    return tensor


def test_status_and_raw_names_are_explicit():
    assert (
        CHECKPOINT_MAPPING_STATUS
        == "CONTRACTUAL, NOT CHECKPOINT-VERIFIED"
    )
    assert RAW_QUERY_TENSOR_NAMES == (
        "middle_cycle_cross_pass_queries",
        "middle_cycle_cross_pass_kv_queries",
    )
    assert INTERNAL_QUERY_SHAPE == (12, 4, D)


def test_conversion_places_streams_by_declared_index_not_position():
    # Deliberately scrambled declarations: slot order differs from any
    # plausible concatenation order in both tensors.
    first = _marked_raw(12, stream_markers=[30, 10])   # slots: MOE, Q
    second = _marked_raw(12, stream_markers=[21, 22])  # slots: V, K
    raw = {
        "middle_cycle_cross_pass_queries": first,
        "middle_cycle_cross_pass_kv_queries": second,
        "unrelated_checkpoint_tensor": torch.zeros(3),
    }
    layouts = [
        RawQueryLayout(
            "middle_cycle_cross_pass_queries",
            (CrossPassStream.MOE, CrossPassStream.Q),
        ),
        RawQueryLayout(
            "middle_cycle_cross_pass_kv_queries",
            (CrossPassStream.V, CrossPassStream.K),
        ),
    ]

    internal = convert_raw_queries(raw, layouts)

    assert internal.shape == (12, 4, D)
    # Q comes from first tensor slot 1 (marker 10), MOE from slot 0 (30),
    # K from second tensor slot 1 (22), V from slot 0 (21).
    expected_markers = {
        CrossPassStream.Q: 10,
        CrossPassStream.K: 22,
        CrossPassStream.V: 21,
        CrossPassStream.MOE: 30,
    }
    for stream, marker in expected_markers.items():
        for layer in (0, 5, 11):
            expected_value = marker * 1000.0 + layer
            assert torch.equal(
                internal[layer, int(stream)],
                torch.full((D,), expected_value),
            )


def test_conversion_supports_layer_axis_one():
    first = _marked_raw(12, stream_markers=[1, 2])
    transposed = first.movedim(0, 1).contiguous()  # [streams, layers, D]
    second = _marked_raw(12, stream_markers=[3, 4])

    raw = {
        "middle_cycle_cross_pass_queries": transposed,
        "middle_cycle_cross_pass_kv_queries": second,
    }
    layouts = [
        RawQueryLayout(
            "middle_cycle_cross_pass_queries",
            (CrossPassStream.Q, CrossPassStream.K),
            layer_axis=1,
        ),
        RawQueryLayout(
            "middle_cycle_cross_pass_kv_queries",
            (CrossPassStream.V, CrossPassStream.MOE),
            layer_axis=0,
        ),
    ]

    internal = convert_raw_queries(raw, layouts)

    assert torch.equal(internal[:, 0], first[:, 0])
    assert torch.equal(internal[:, 1], first[:, 1])
    assert torch.equal(internal[:, 2], second[:, 0])
    assert torch.equal(internal[:, 3], second[:, 1])


def test_conversion_single_tensor_all_streams_and_dtype_preserved():
    raw_tensor = _marked_raw(12, stream_markers=[1, 2, 3, 4]).to(
        torch.bfloat16
    )
    layouts = [
        RawQueryLayout(
            "middle_cycle_cross_pass_queries",
            (
                CrossPassStream.Q,
                CrossPassStream.K,
                CrossPassStream.V,
                CrossPassStream.MOE,
            ),
        )
    ]

    internal = convert_raw_queries(
        {"middle_cycle_cross_pass_queries": raw_tensor},
        layouts,
    )

    assert internal.dtype == torch.bfloat16
    assert torch.equal(internal, raw_tensor)


def test_conversion_rejects_missing_duplicate_or_unknown_streams():
    raw = {
        "a": _marked_raw(12, [1, 2]),
        "b": _marked_raw(12, [3, 4]),
    }

    # Missing MOE entirely.
    with pytest.raises(ValueError):
        convert_raw_queries(
            raw,
            [
                RawQueryLayout("a", (CrossPassStream.Q, CrossPassStream.K)),
                RawQueryLayout("b", (CrossPassStream.V, CrossPassStream.V)),
            ],
        )

    # Duplicate Q across tensors (and hence a missing stream).
    with pytest.raises(ValueError):
        convert_raw_queries(
            raw,
            [
                RawQueryLayout("a", (CrossPassStream.Q, CrossPassStream.K)),
                RawQueryLayout("b", (CrossPassStream.Q, CrossPassStream.V)),
            ],
        )

    # Duplicate within one layout is rejected at declaration time.
    with pytest.raises(ValueError):
        RawQueryLayout(
            "a",
            (CrossPassStream.Q, CrossPassStream.Q),
        )

    # Invalid stream value.
    with pytest.raises(ValueError):
        RawQueryLayout("a", (99,))


def test_conversion_rejects_missing_tensor_and_bad_shapes():
    layouts = [
        RawQueryLayout(
            "middle_cycle_cross_pass_queries",
            (CrossPassStream.Q, CrossPassStream.K),
        ),
        RawQueryLayout(
            "middle_cycle_cross_pass_kv_queries",
            (CrossPassStream.V, CrossPassStream.MOE),
        ),
    ]
    good_first = _marked_raw(12, [1, 2])
    good_second = _marked_raw(12, [3, 4])

    with pytest.raises(ValueError):
        convert_raw_queries(
            {"middle_cycle_cross_pass_queries": good_first},
            layouts,
        )

    with pytest.raises(ValueError):
        convert_raw_queries(
            {
                "middle_cycle_cross_pass_queries": _marked_raw(11, [1, 2]),
                "middle_cycle_cross_pass_kv_queries": good_second,
            },
            layouts,
        )

    with pytest.raises(ValueError):
        convert_raw_queries(
            {
                "middle_cycle_cross_pass_queries": _marked_raw(12, [1, 2, 3]),
                "middle_cycle_cross_pass_kv_queries": good_second,
            },
            layouts,
        )

    bad_hidden = torch.zeros((12, 2, D - 1))
    with pytest.raises(ValueError):
        convert_raw_queries(
            {
                "middle_cycle_cross_pass_queries": bad_hidden,
                "middle_cycle_cross_pass_kv_queries": good_second,
            },
            layouts,
        )

    with pytest.raises(ValueError):
        convert_raw_queries(
            {
                "middle_cycle_cross_pass_queries": good_first[0],
                "middle_cycle_cross_pass_kv_queries": good_second,
            },
            layouts,
        )


def test_conversion_rejects_dtype_mismatch():
    layouts = [
        RawQueryLayout(
            "middle_cycle_cross_pass_queries",
            (CrossPassStream.Q, CrossPassStream.K),
        ),
        RawQueryLayout(
            "middle_cycle_cross_pass_kv_queries",
            (CrossPassStream.V, CrossPassStream.MOE),
        ),
    ]

    with pytest.raises(TypeError):
        convert_raw_queries(
            {
                "middle_cycle_cross_pass_queries": _marked_raw(12, [1, 2]),
                "middle_cycle_cross_pass_kv_queries": _marked_raw(
                    12, [3, 4]
                ).to(torch.bfloat16),
            },
            layouts,
        )


def test_core_local_to_physical_mapping():
    assert [core_local_to_physical_layer(i) for i in range(12)] == list(
        range(6, 18)
    )
    assert [physical_to_core_local_layer(i) for i in range(6, 18)] == list(
        range(12)
    )

    for bad_local in (-1, 12, 100):
        with pytest.raises(ValueError):
            core_local_to_physical_layer(bad_local)

    for bad_physical in (0, 5, 18, 23):
        with pytest.raises(ValueError):
            physical_to_core_local_layer(bad_physical)

    with pytest.raises(ValueError):
        core_local_to_physical_layer(24)

    with pytest.raises(TypeError):
        core_local_to_physical_layer(1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        core_local_to_physical_layer(True)  # type: ignore[arg-type]


def test_queries_for_visit_is_pass_invariant_and_core_only():
    internal = _marked_raw(12, [1, 2, 3, 4])

    pass1 = queries_for_visit(internal, 6, 0)
    pass2 = queries_for_visit(internal, 6, 1)
    pass3 = queries_for_visit(internal, 6, 2)

    assert pass1.shape == (4, D)
    assert torch.equal(pass1, internal[0])
    assert torch.equal(pass1, pass2)
    assert torch.equal(pass1, pass3)

    assert torch.equal(queries_for_visit(internal, 17, 2), internal[11])

    # Recurrent passes on non-core layers are invalid visits.
    with pytest.raises(ValueError):
        queries_for_visit(internal, 5, 1)
    with pytest.raises(ValueError):
        queries_for_visit(internal, 18, 2)
    with pytest.raises(ValueError):
        queries_for_visit(internal, 6, 3)

    with pytest.raises(ValueError):
        queries_for_visit(internal[:11], 6, 0)
