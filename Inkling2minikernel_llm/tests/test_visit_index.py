"""Tests for the immutable loop contract and 48-visit mapping."""

from __future__ import annotations

import dataclasses

import pytest

from loop.contract import (
    BLOCK_SIZE,
    CONTRACT,
    CORE_END,
    CORE_LAYERS,
    CORE_START,
    CROSS_PASS_QUERY_INDEX,
    CROSS_PASS_QUERY_ORDER,
    GATE_PARAMETER_SHAPES,
    GATE_RANK,
    HIDDEN_SIZE,
    K_WIDTH,
    NUM_LOGICAL_VISITS,
    NUM_PASSES,
    NUM_PHYSICAL_LAYERS,
    PACKED_QKV_WIDTH,
    Q_WIDTH,
    STACKED_GATE_PARAMETER_SHAPES,
    V_WIDTH,
    BlockId,
    cache_index,
    core_visit_pairs,
    pass_index_table,
    physical_layer_index_table,
    physical_layer_to_block,
    validate_pass_for_layer,
    visible_source_count,
    visible_source_names,
)
from loop.visit_index import (
    execution_visit_indices,
    iter_execution_schedule,
    iter_logical_visits,
    visit_coordinate,
    visit_index,
)


def test_confirmed_dimensions():
    assert HIDDEN_SIZE == 2304
    assert GATE_RANK == 64
    assert BLOCK_SIZE == 6
    assert CORE_START == 6
    assert CORE_END == 18
    assert NUM_PASSES == 3
    assert NUM_PHYSICAL_LAYERS == 24
    assert NUM_LOGICAL_VISITS == 48

    assert CONTRACT.num_query_heads == 24
    assert CONTRACT.num_key_value_heads == 8
    assert CONTRACT.head_dimension == 128
    assert Q_WIDTH == 3072
    assert K_WIDTH == 1024
    assert V_WIDTH == 1024
    assert PACKED_QKV_WIDTH == 5120


def test_contract_is_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        CONTRACT.hidden_size = 1  # type: ignore[misc]

    with pytest.raises(TypeError):
        GATE_PARAMETER_SHAPES["P"] = (1, 1)  # type: ignore[index]

    with pytest.raises(TypeError):
        STACKED_GATE_PARAMETER_SHAPES["F"] = (1, 1)  # type: ignore[index]


def test_physical_blocks():
    expected = {
        **{layer: BlockId.B1 for layer in range(0, 6)},
        **{layer: BlockId.B2 for layer in range(6, 12)},
        **{layer: BlockId.B3 for layer in range(12, 18)},
        **{layer: BlockId.B4 for layer in range(18, 24)},
    }
    for layer_idx, block in expected.items():
        assert physical_layer_to_block(layer_idx) == block

    assert BlockId.B1.layer_start == 0
    assert BlockId.B1.layer_end == 6
    assert BlockId.B2.layer_start == 6
    assert BlockId.B3.layer_end == 18
    assert BlockId.B4.layer_indices == tuple(range(18, 24))


def test_query_order_and_gate_shapes():
    assert CROSS_PASS_QUERY_ORDER == ("Q", "K", "V", "MOE")
    assert CROSS_PASS_QUERY_INDEX == {
        "Q": 0,
        "K": 1,
        "V": 2,
        "MOE": 3,
    }

    assert GATE_PARAMETER_SHAPES["P"] == (64, 4608)
    assert GATE_PARAMETER_SHAPES["F"] == (2304, 64)
    assert GATE_PARAMETER_SHAPES["G"] == (2304, 64)
    assert STACKED_GATE_PARAMETER_SHAPES["P"] == (4, 64, 4608)
    assert STACKED_GATE_PARAMETER_SHAPES["F"] == (4, 2304, 64)
    assert STACKED_GATE_PARAMETER_SHAPES["G"] == (4, 2304, 64)


def test_required_visit_index_mapping():
    expected = {
        (0, 0): 0,
        (5, 0): 5,
        (6, 0): 6,
        (17, 0): 17,
        (18, 0): 18,
        (23, 0): 23,
        (6, 1): 24,
        (17, 1): 35,
        (6, 2): 36,
        (17, 2): 47,
    }
    for (layer_idx, pass_idx), expected_index in expected.items():
        assert visit_index(layer_idx, pass_idx) == expected_index
        assert cache_index(layer_idx, pass_idx) == expected_index


def test_cache_index_matches_visit_index_for_every_valid_pair():
    for layer_idx in range(NUM_PHYSICAL_LAYERS):
        assert cache_index(layer_idx, 0) == visit_index(layer_idx, 0)

    for pass_idx in (1, 2):
        for layer_idx in CORE_LAYERS:
            assert cache_index(layer_idx, pass_idx) == visit_index(
                layer_idx, pass_idx
            )


def test_all_visits_are_unique_and_complete():
    visits = list(iter_logical_visits())
    assert len(visits) == NUM_LOGICAL_VISITS
    assert [visit.visit_index for visit in visits] == list(
        range(NUM_LOGICAL_VISITS)
    )
    assert len({visit.cache_index for visit in visits}) == 48
    assert len(
        {(visit.layer_idx, visit.pass_idx) for visit in visits}
    ) == 48


def test_visit_coordinate_inverse():
    for visit in iter_logical_visits():
        assert visit_coordinate(visit.visit_index) == (
            visit.layer_idx,
            visit.pass_idx,
        )


def test_execution_order_is_48_unique_visits():
    schedule = list(iter_execution_schedule())
    assert len(schedule) == 48
    assert len({visit.visit_index for visit in schedule}) == 48

    layers = [visit.layer_idx for visit in schedule]
    passes = [visit.pass_idx for visit in schedule]

    assert layers == (
        list(range(0, 6))
        + list(range(6, 18)) * 3
        + list(range(18, 24))
    )

    assert passes == (
        [0] * 6
        + [0] * 12
        + [1] * 12
        + [2] * 12
        + [0] * 6
    )

    assert execution_visit_indices() == (
        tuple(range(0, 18))
        + tuple(range(24, 36))
        + tuple(range(36, 48))
        + tuple(range(18, 24))
    )


def test_visit_flags():
    schedule = list(iter_execution_schedule())
    assert all(not visit.is_core for visit in schedule[:6])
    assert all(visit.is_core for visit in schedule[6:42])
    assert all(not visit.is_core for visit in schedule[42:])


def test_source_counts_by_block():
    # Real-model entrance counts: at a block's first layer the current
    # residual is the previous block output (already listed), so Bk
    # starts with k sources; later layers include the partial (k + 1).
    expected = {
        0: 1,
        **{layer: 2 for layer in range(1, 6)},
        6: 2,
        **{layer: 3 for layer in range(7, 12)},
        12: 3,
        **{layer: 4 for layer in range(13, 18)},
        18: 4,
        **{layer: 5 for layer in range(19, 24)},
    }
    assert set(expected) == set(range(NUM_PHYSICAL_LAYERS))
    for layer_idx, count in expected.items():
        assert visible_source_count(layer_idx) == count

    # The four explicitly required checks (entrance-time counts).
    assert visible_source_count(6) == 2
    assert visible_source_count(11) == 3
    assert visible_source_count(12) == 3
    assert visible_source_count(17) == 4

    # After an attention update at a block's first layer, the partial
    # (attention output alone) becomes a source for the MoE read.
    assert visible_source_count(6, active_has_updates=True) == 3
    assert visible_source_count(12, active_has_updates=True) == 4
    assert visible_source_count(0, active_has_updates=True) == 2


def test_source_names():
    assert visible_source_names(6) == ("v0", "B1")
    assert visible_source_names(11) == ("v0", "B1", "active_B2")
    assert visible_source_names(12) == ("v0", "B1", "B2")
    assert visible_source_names(17) == (
        "v0",
        "B1",
        "B2",
        "active_B3",
    )
    assert visible_source_names(0) == ("v0",)
    assert visible_source_names(1) == ("v0", "active_B1")
    assert visible_source_names(23) == (
        "v0",
        "B1",
        "B2",
        "B3",
        "active_B4",
    )
    assert visible_source_names(6, active_has_updates=True) == (
        "v0",
        "B1",
        "active_B2",
    )


def test_core_visit_pairs():
    pairs = core_visit_pairs()
    assert len(pairs) == 36
    assert pairs[0] == (6, 0)
    assert pairs[11] == (17, 0)
    assert pairs[12] == (6, 1)
    assert pairs[-1] == (17, 2)


def test_logical_index_tables():
    layers = physical_layer_index_table()
    passes = pass_index_table()
    assert len(layers) == len(passes) == 48

    assert layers[0] == 0
    assert layers[23] == 23
    assert layers[24] == 6
    assert layers[35] == 17
    assert layers[36] == 6
    assert layers[47] == 17

    assert passes[0] == 0
    assert passes[23] == 0
    assert passes[24] == 1
    assert passes[35] == 1
    assert passes[36] == 2
    assert passes[47] == 2


@pytest.mark.parametrize(
    "layer_idx, pass_idx",
    [
        (24, 0),
        (-1, 0),
        (0, 1),
        (5, 2),
        (18, 1),
        (23, 2),
    ],
)
def test_rejects_invalid_layer_or_recurrent_non_core(
    layer_idx,
    pass_idx,
):
    with pytest.raises(ValueError):
        visit_index(layer_idx, pass_idx)


@pytest.mark.parametrize("pass_idx", [-1, 3, 4])
def test_rejects_invalid_pass(pass_idx):
    with pytest.raises(ValueError):
        visit_index(6, pass_idx)


@pytest.mark.parametrize("index", [-1, 48, 100])
def test_rejects_invalid_visit_coordinate(index):
    with pytest.raises(ValueError):
        visit_coordinate(index)


def test_rejects_non_integer_coordinates():
    with pytest.raises(TypeError):
        visit_index(6.0, 0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        visit_index(6, True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        visit_coordinate(3.5)  # type: ignore[arg-type]


def test_validate_pass_for_layer():
    assert validate_pass_for_layer(6, 0) == (6, 0)
    assert validate_pass_for_layer(17, 2) == (17, 2)
    with pytest.raises(ValueError):
        validate_pass_for_layer(5, 1)
    with pytest.raises(ValueError):
        validate_pass_for_layer(17, 3)
