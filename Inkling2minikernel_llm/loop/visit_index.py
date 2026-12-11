"""Logical visit-index mapping for the Inkling 2 Mini loop schedule.

A *visit* is one physical layer executing in one pass.  There are 48 logical
visits:

===============  =========================  ====================
Execution order  Coordinates                Logical visit index
===============  =========================  ====================
1                layers 0-5,  pass 0        0-5
2                layers 6-17, pass 0        6-17
3                layers 6-17, pass 1        24-35
4                layers 6-17, pass 2        36-47
5                layers 18-23, pass 0       18-23
===============  =========================  ====================

Logical visit indices are also the KV-cache indices.  They are *not* the
execution order: the coda (layers 18-23) executes last but owns indices
18-23, while core pass 2 owns 24-35 and core pass 3 owns 36-47.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Iterator

from .contract import (
    CORE_END,
    CORE_LAYERS,
    CORE_START,
    NUM_LOGICAL_VISITS,
    NUM_PASSES,
    NUM_PHYSICAL_LAYERS,
    cache_index,
    validate_pass_for_layer,
)


@dataclass(frozen=True, slots=True)
class Visit:
    """One logical layer visit."""

    visit_index: int
    cache_index: int
    layer_idx: int
    pass_idx: int

    @property
    def is_core(self) -> bool:
        return self.pass_idx > 0 or (
            CORE_START <= self.layer_idx < CORE_END
        )


def visit_index(layer_idx: int, pass_idx: int) -> int:
    """Return the logical visit index for a physical layer and pass.

    Required examples::

        visit_index(0, 0)   == 0
        visit_index(5, 0)   == 5
        visit_index(6, 0)   == 6
        visit_index(17, 0)  == 17
        visit_index(18, 0)  == 18
        visit_index(23, 0)  == 23
        visit_index(6, 1)   == 24
        visit_index(17, 1)  == 35
        visit_index(6, 2)   == 36
        visit_index(17, 2)  == 47
    """
    return cache_index(layer_idx, pass_idx)


def visit_coordinate(index: int) -> tuple[int, int]:
    """Invert :func:`visit_index` and return ``(layer_idx, pass_idx)``."""
    if isinstance(index, bool) or not isinstance(index, int):
        raise TypeError("visit index must be an integer")
    if not 0 <= index < NUM_LOGICAL_VISITS:
        raise ValueError(
            f"visit index must be in [0, {NUM_LOGICAL_VISITS - 1}], "
            f"received {index}"
        )

    if index < NUM_PHYSICAL_LAYERS:
        return index, 0
    if index < 24 + (CORE_END - CORE_START):
        return CORE_START + (index - 24), 1
    return CORE_START + (index - 36), 2


def make_visit(layer_idx: int, pass_idx: int) -> Visit:
    """Build a :class:`Visit` from a validated layer/pass pair."""
    validate_pass_for_layer(layer_idx, pass_idx)
    index = visit_index(layer_idx, pass_idx)
    return Visit(
        visit_index=index,
        cache_index=cache_index(layer_idx, pass_idx),
        layer_idx=layer_idx,
        pass_idx=pass_idx,
    )


def iter_logical_visits() -> Iterator[Visit]:
    """Yield all 48 visits in logical visit-index order."""
    for index in range(NUM_LOGICAL_VISITS):
        layer_idx, pass_idx = visit_coordinate(index)
        yield Visit(
            visit_index=index,
            cache_index=cache_index(layer_idx, pass_idx),
            layer_idx=layer_idx,
            pass_idx=pass_idx,
        )


def iter_execution_schedule() -> Iterator[Visit]:
    """Yield the 48 visits in actual execution order.

    Order::

        prelude 0-5
        core pass 1 (6-17)
        core pass 2 (6-17)
        core pass 3 (6-17)
        coda 18-23
    """
    for layer_idx in range(0, CORE_START):
        yield make_visit(layer_idx, 0)

    for pass_idx in range(NUM_PASSES):
        for layer_idx in CORE_LAYERS:
            yield make_visit(layer_idx, pass_idx)

    for layer_idx in range(CORE_END, NUM_PHYSICAL_LAYERS):
        yield make_visit(layer_idx, 0)


def execution_visit_indices() -> tuple[int, ...]:
    """Return the logical visit indices in execution order."""
    return tuple(
        visit.visit_index for visit in iter_execution_schedule()
    )


__all__ = [
    "Visit",
    "cache_index",
    "execution_visit_indices",
    "iter_execution_schedule",
    "iter_logical_visits",
    "make_visit",
    "visit_coordinate",
    "visit_index",
]
