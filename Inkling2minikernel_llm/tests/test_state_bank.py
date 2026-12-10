"""Tests for loop state-bank transitions and aliasing rules."""

from __future__ import annotations

import pytest
import torch

from loop.contract import (
    CONTRACT,
    BlockId,
    visible_source_count,
)
from loop.state_bank import (
    FrozenPassMessages,
    LoopStateBank,
)

T = 3
D = CONTRACT.hidden_size


def _tensor(value: float, dtype: torch.dtype) -> torch.Tensor:
    return torch.full((T, D), value, dtype=dtype)


def _random(dtype: torch.dtype, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randn(
        (T, D),
        dtype=torch.float32,
        generator=generator,
    ).to(dtype)


def _previous(dtype: torch.dtype) -> FrozenPassMessages:
    return FrozenPassMessages(
        _random(dtype, seed=11),
        _random(dtype, seed=12),
    )


def _finished_pass_state(
    dtype: torch.dtype = torch.float32,
    pass_idx: int = 0,
) -> tuple[LoopStateBank, FrozenPassMessages | None]:
    v0 = _tensor(0.0, dtype)
    b1 = _tensor(1.0, dtype)
    previous = _previous(dtype) if pass_idx > 0 else None
    state = LoopStateBank.start_core_pass(
        v0,
        b1,
        pass_idx=pass_idx,
        previous=previous,
    )

    for layer_idx in range(6, 12):
        state.update_active_sum(
            _tensor(float(layer_idx - 5), dtype),
            layer_idx=layer_idx,
        )
    state.complete_b2()

    for layer_idx in range(12, 18):
        state.update_active_sum(
            _tensor(float(layer_idx - 11), dtype),
            layer_idx=layer_idx,
        )
    state.complete_b3()

    return state, previous


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_core_pass_start_resets_current_state(dtype):
    v0 = _random(dtype, seed=1)
    b1 = _random(dtype, seed=2)
    state = LoopStateBank.start_core_pass(v0, b1, pass_idx=0)

    assert state.pass_idx == 0
    assert state.active_block == BlockId.B2
    assert len(state.completed_blocks) == 1
    assert torch.equal(state.completed_blocks[0], b1)
    assert torch.equal(state.active_sum, torch.zeros_like(v0))
    assert state.previous_messages is None

    sources = state.visible_sources(6)
    assert sources.shape == (T, 3, D)
    assert torch.equal(sources[:, 0], v0)
    assert torch.equal(sources[:, 1], b1)
    # Zero active B2 is included as a source at the block's first layer.
    assert torch.equal(sources[:, 2], torch.zeros_like(v0))

    assert state.visible_source_count(6) == 3
    assert state.visible_source_names(6) == ("v0", "B1", "active_B2")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_pass_1_2_require_previous_bank(dtype):
    v0 = _tensor(0.0, dtype)
    b1 = _tensor(1.0, dtype)
    previous = _previous(dtype)

    with pytest.raises(ValueError):
        LoopStateBank.start_core_pass(v0, b1, pass_idx=1)

    for pass_idx in (1, 2):
        state = LoopStateBank.start_core_pass(
            v0,
            b1,
            pass_idx=pass_idx,
            previous=previous,
        )
        assert state.pass_idx == pass_idx
        assert state.previous_messages is not None
        assert torch.equal(state.previous_b2, previous.b2)
        assert torch.equal(state.previous_b3, previous.b3)

        # Pass reset: only v0 + B1 are visible plus the zero active B2.
        assert len(state.completed_blocks) == 1
        assert torch.equal(state.active_sum, torch.zeros_like(v0))
        assert state.visible_source_count(6) == 3


def test_pass_0_rejects_previous_bank():
    dtype = torch.float32
    with pytest.raises(ValueError):
        LoopStateBank.start_core_pass(
            _tensor(0.0, dtype),
            _tensor(1.0, dtype),
            pass_idx=0,
            previous=_previous(dtype),
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_block_boundary_append_and_zero_active(dtype):
    v0 = _tensor(0.0, dtype)
    b1 = _tensor(1.0, dtype)
    state = LoopStateBank.start_core_pass(v0, b1, pass_idx=0)

    expected_b2 = torch.zeros_like(v0)
    for layer_idx in range(6, 12):
        update = _tensor(float(layer_idx - 5), dtype)
        expected_b2 = expected_b2 + update
        state.update_active_sum(update, layer_idx=layer_idx)

    assert torch.equal(state.active_sum, expected_b2)
    completed_b2 = state.complete_b2()
    assert torch.equal(completed_b2, expected_b2)

    assert len(state.completed_blocks) == 2
    assert torch.equal(state.completed_blocks[1], expected_b2)
    assert state.active_block == BlockId.B3
    assert torch.equal(state.active_sum, torch.zeros_like(v0))

    sources = state.visible_sources(12)
    assert sources.shape == (T, 4, D)
    assert torch.equal(sources[:, 0], v0)
    assert torch.equal(sources[:, 1], b1)
    assert torch.equal(sources[:, 2], expected_b2)
    assert torch.equal(sources[:, 3], torch.zeros_like(v0))

    expected_b3 = torch.zeros_like(v0)
    for layer_idx in range(12, 18):
        update = _tensor(float(layer_idx - 11), dtype)
        expected_b3 = expected_b3 + update
        state.update_active_sum(update, layer_idx=layer_idx)

    completed_b3 = state.complete_b3()
    assert torch.equal(completed_b3, expected_b3)
    assert len(state.completed_blocks) == 3
    assert torch.equal(state.active_sum, torch.zeros_like(v0))
    assert state.active_block == BlockId.B4


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_source_counts_at_required_layers(dtype):
    state = LoopStateBank.start_core_pass(
        _tensor(0.0, dtype),
        _tensor(1.0, dtype),
        pass_idx=0,
    )

    assert state.visible_source_count(6) == 3
    assert visible_source_count(6) == 3

    for layer_idx in range(6, 11):
        state.update_active_sum(_tensor(1.0, dtype), layer_idx=layer_idx)

    assert state.visible_source_count(11) == 3
    assert visible_source_count(11) == 3

    state.complete_b2()

    assert state.visible_source_count(12) == 4
    assert visible_source_count(12) == 4

    for layer_idx in range(12, 17):
        state.update_active_sum(_tensor(1.0, dtype), layer_idx=layer_idx)

    assert state.visible_source_count(17) == 4
    assert visible_source_count(17) == 4

    sources = state.visible_sources(17)
    assert sources.shape == (T, 4, D)


def test_source_order_with_identifiable_values():
    dtype = torch.float32
    v0 = _tensor(0.0, dtype)
    b1 = _tensor(1.0, dtype)
    state = LoopStateBank.start_core_pass(v0, b1, pass_idx=0)

    sources = state.visible_sources(6)
    assert [float(sources[0, index, 0]) for index in range(3)] == [
        0.0,
        1.0,
        0.0,
    ]

    state.update_active_sum(_tensor(2.0, dtype), layer_idx=6)
    sources = state.visible_sources(6)
    assert [float(sources[0, index, 0]) for index in range(3)] == [
        0.0,
        1.0,
        2.0,
    ]

    state.complete_b2()
    sources = state.visible_sources(12)
    assert [float(sources[0, index, 0]) for index in range(4)] == [
        0.0,
        1.0,
        2.0,
        0.0,
    ]

    state.update_active_sum(_tensor(3.0, dtype), layer_idx=12)
    sources = state.visible_sources(12)
    assert [float(sources[0, index, 0]) for index in range(4)] == [
        0.0,
        1.0,
        2.0,
        3.0,
    ]


def test_zero_active_source_present_at_block_start_and_after_update():
    dtype = torch.float32
    v0 = _tensor(0.0, dtype)
    b1 = _tensor(1.0, dtype)
    state = LoopStateBank.start_core_pass(v0, b1, pass_idx=0)

    # The zero active source is present from the first layer of the block.
    assert state.current_source_count(6) == 3
    assert state.visible_source_names(6) == ("v0", "B1", "active_B2")
    sources = state.visible_sources(6)
    assert torch.equal(sources[:, 2], torch.zeros_like(v0))

    state.update_active_sum(_tensor(2.0, dtype), layer_idx=6)

    # The count does not change after the update; only the values do.
    assert state.active_updates == 1
    assert state.current_source_count(6) == 3
    assert state.visible_source_names(6) == ("v0", "B1", "active_B2")
    sources = state.visible_sources(6)
    assert sources.shape == (T, 3, D)
    assert torch.equal(sources[:, 2], _tensor(2.0, dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_pass_reset_and_frozen_bank(dtype):
    state, _ = _finished_pass_state(dtype=dtype, pass_idx=0)

    frozen = state.finish_core_pass()
    old_b2 = frozen.b2.clone()
    old_b3 = frozen.b3.clone()

    next_state = state.start_next_core_pass()

    assert next_state.pass_idx == 1
    assert next_state.active_block == BlockId.B2
    assert torch.equal(next_state.active_sum, torch.zeros_like(old_b2))
    assert len(next_state.completed_blocks) == 1
    assert torch.equal(next_state.previous_b2, old_b2)
    assert torch.equal(next_state.previous_b3, old_b3)

    # The frozen bank is not part of the visible source list; the third
    # source is the zero active B2 sum.
    assert next_state.visible_source_count(6) == 3
    sources = next_state.visible_sources(6)
    assert sources.shape == (T, 3, D)
    assert torch.equal(sources[:, 0], next_state.v0)
    assert torch.equal(sources[:, 1], next_state.completed_blocks[0])
    assert torch.equal(sources[:, 2], torch.zeros_like(old_b2))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_frozen_previous_bank_is_not_mutated(dtype):
    state, _ = _finished_pass_state(dtype=dtype, pass_idx=0)
    frozen = state.finish_core_pass()
    frozen_b2 = frozen.b2.clone()
    frozen_b3 = frozen.b3.clone()

    next_state = LoopStateBank.start_core_pass(
        state.v0,
        state.completed_blocks[0],
        pass_idx=1,
        previous=frozen,
    )

    # Accumulate and complete the new pass.
    for layer_idx in range(6, 12):
        next_state.update_active_sum(
            _tensor(10.0, dtype),
            layer_idx=layer_idx,
        )
    next_state.complete_b2()

    for layer_idx in range(12, 18):
        next_state.update_active_sum(
            _tensor(20.0, dtype),
            layer_idx=layer_idx,
        )
    next_state.complete_b3()

    assert torch.equal(frozen.b2, frozen_b2)
    assert torch.equal(frozen.b3, frozen_b3)
    assert torch.equal(next_state.previous_b2, frozen_b2)
    assert torch.equal(next_state.previous_b3, frozen_b3)

    # The current completed sums are distinct allocations.
    assert next_state.completed_blocks[1].data_ptr() != frozen.b2.data_ptr()
    assert next_state.completed_blocks[2].data_ptr() != frozen.b3.data_ptr()
    assert not torch.equal(next_state.completed_blocks[1], frozen.b2)
    assert not torch.equal(next_state.completed_blocks[2], frozen.b3)


def test_begin_pass_clones_previous_bank():
    state, _ = _finished_pass_state(dtype=torch.float32, pass_idx=0)
    frozen = state.finish_core_pass()

    next_state = LoopStateBank.start_core_pass(
        state.v0,
        state.completed_blocks[0],
        pass_idx=1,
        previous=frozen,
    )

    assert next_state.previous_b2.data_ptr() != frozen.b2.data_ptr()
    assert next_state.previous_b3.data_ptr() != frozen.b3.data_ptr()

    # Corrupting the caller's object must not corrupt the state bank.
    frozen.b2.add_(123.0)
    frozen.b3.add_(456.0)
    assert not torch.equal(next_state.previous_b2, frozen.b2)
    assert not torch.equal(next_state.previous_b3, frozen.b3)


def test_finish_core_pass_requires_completed_b2_and_b3():
    state = LoopStateBank.start_core_pass(
        _tensor(0.0, torch.float32),
        _tensor(1.0, torch.float32),
        pass_idx=0,
    )

    with pytest.raises(RuntimeError):
        state.finish_core_pass()

    state.update_active_sum(_tensor(1.0, torch.float32), layer_idx=6)
    state.complete_b2()

    with pytest.raises(RuntimeError):
        state.finish_core_pass()


def test_wrong_block_updates_and_completion_are_rejected():
    state = LoopStateBank.start_core_pass(
        _tensor(0.0, torch.float32),
        _tensor(1.0, torch.float32),
        pass_idx=0,
    )

    with pytest.raises(ValueError):
        state.update_active_sum(
            _tensor(1.0, torch.float32),
            layer_idx=12,
        )
    with pytest.raises(ValueError):
        state.visible_sources(12)
    with pytest.raises(RuntimeError):
        state.complete_b3()

    state.complete_b2()
    with pytest.raises(ValueError):
        state.update_active_sum(
            _tensor(1.0, torch.float32),
            layer_idx=6,
        )
    with pytest.raises(RuntimeError):
        state.complete_b2()


def test_shape_and_dtype_validation():
    dtype = torch.float32
    v0 = _tensor(0.0, dtype)

    with pytest.raises(ValueError):
        LoopStateBank(v0[:, :-1])

    with pytest.raises(ValueError):
        LoopStateBank(v0.unsqueeze(0))

    with pytest.raises(TypeError):
        LoopStateBank(v0.to(torch.int32))

    state = LoopStateBank.start_core_pass(
        v0,
        _tensor(1.0, dtype),
        pass_idx=0,
    )

    with pytest.raises(ValueError):
        state.update_active_sum(
            torch.zeros((T, D - 1), dtype=dtype),
            layer_idx=6,
        )

    with pytest.raises(TypeError):
        state.update_active_sum(
            torch.zeros((T, D), dtype=torch.float16),
            layer_idx=6,
        )


def test_frozen_pass_messages_validation():
    dtype = torch.float32
    b2 = _tensor(1.0, dtype)
    b3 = _tensor(2.0, dtype)

    frozen = FrozenPassMessages(b2, b3)
    assert frozen.clone().b2.data_ptr() != b2.data_ptr()

    with pytest.raises(ValueError):
        FrozenPassMessages(b2[:, :-1], b3)
    with pytest.raises(ValueError):
        FrozenPassMessages(b2, b3[:1])
    with pytest.raises(TypeError):
        FrozenPassMessages(b2.to(torch.int32), b3.to(torch.int32))


def test_no_nan_or_inf_after_transitions():
    state, _ = _finished_pass_state(
        dtype=torch.bfloat16,
        pass_idx=0,
    )
    frozen = state.finish_core_pass()

    for tensor in (
        state.v0,
        state.active_sum,
        *state.completed_blocks,
        frozen.b2,
        frozen.b3,
    ):
        assert torch.isfinite(tensor).all()
