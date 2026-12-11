"""Immutable loop contract for Inkling 2 Mini.

This module is the single source of truth for the physical block layout,
loop-pass indexing, cache indexing and the tensor shapes used by the
loop-aware kernels.

The contract is deliberately small and declarative.  It contains no
inference logic and no tensors, so it can be imported by references, Triton
kernels, tests and checkpoint-conversion code without creating a cycle.

Important conventions
---------------------
* Pass indices are zero based.  ``pass_idx == 0`` is the first physical
  traversal of layers 0-23 (prelude + core pass 1 + coda).  ``pass_idx == 1``
  and ``pass_idx == 2`` are the second and third core passes.
* Only core layers 6-17 may run with ``pass_idx > 0``.
* A visit's cache index is identical to its logical visit index.
* Real-model AttnRes semantics (verified against llama.cpp/splash):
  the partial state is the current residual stream.  At a block's first
  layer the residual *is* the previous block's output, which is not yet
  on the stack, so the attention source list is ``[v0, completed
  blocks ...]`` with no extra zero source; from the second layer on the
  accumulating partial joins the list.  Layer 0 has no attention mix at
  all.  Entrance counts are therefore B1: 1(no mix)/2, B2: 2/3, B3: 3/4,
  B4: 4/5.  See ``docs/loop_contract.md``.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from enum import IntEnum
from types import MappingProxyType
from typing import Final, Mapping


class BlockId(IntEnum):
    """Physical six-layer block identifier."""

    B1 = 1
    B2 = 2
    B3 = 3
    B4 = 4

    @property
    def layer_start(self) -> int:
        """Inclusive first physical layer of the block."""
        return (self.value - 1) * 6

    @property
    def layer_end(self) -> int:
        """Exclusive end physical layer of the block."""
        return self.value * 6

    @property
    def layer_indices(self) -> tuple[int, ...]:
        return tuple(range(self.layer_start, self.layer_end))

    @property
    def name(self) -> str:
        return f"B{self.value}"


@dataclass(frozen=True, slots=True)
class LoopContract:
    """Frozen dimensional and scheduling contract for Inkling 2 Mini."""

    hidden_size: int = 2304
    gate_rank: int = 64
    block_size: int = 6
    core_start: int = 6
    core_end: int = 18
    num_passes: int = 3
    num_physical_layers: int = 24
    num_logical_visits: int = 48

    num_query_heads: int = 24
    num_key_value_heads: int = 8
    head_dimension: int = 128

    query_order: tuple[str, ...] = ("Q", "K", "V", "MOE")

    def __post_init__(self) -> None:
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if self.gate_rank <= 0:
            raise ValueError("gate_rank must be positive")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.core_start % self.block_size != 0:
            raise ValueError("core_start must align with a block boundary")
        if self.core_end % self.block_size != 0:
            raise ValueError("core_end must align with a block boundary")
        if self.core_start >= self.core_end:
            raise ValueError("core_start must be less than core_end")
        if self.num_physical_layers % self.block_size != 0:
            raise ValueError(
                "num_physical_layers must be divisible by block_size"
            )
        if self.num_physical_layers != self.block_size * len(BlockId):
            raise ValueError(
                "num_physical_layers must equal block_size * 4"
            )
        if self.num_passes != 3:
            raise ValueError("Inkling 2 Mini requires exactly three passes")
        if self.query_order != ("Q", "K", "V", "MOE"):
            raise ValueError(
                "query_order must be ('Q', 'K', 'V', 'MOE')"
            )

        expected_visits = (
            self.core_start
            + (self.core_end - self.core_start) * self.num_passes
            + (self.num_physical_layers - self.core_end)
        )
        if self.num_logical_visits != expected_visits:
            raise ValueError(
                "num_logical_visits does not match the 48-visit schedule"
            )

    @property
    def q_width(self) -> int:
        return self.num_query_heads * self.head_dimension

    @property
    def k_width(self) -> int:
        return self.num_key_value_heads * self.head_dimension

    @property
    def v_width(self) -> int:
        return self.num_key_value_heads * self.head_dimension

    @property
    def packed_qkv_width(self) -> int:
        return self.q_width + self.k_width + self.v_width

    @property
    def gate_down_width(self) -> int:
        """Width of concat(norm(x), norm(m)) before the P projection."""
        return 2 * self.hidden_size

    @property
    def gate_parameter_shapes(self) -> Mapping[str, tuple[int, ...]]:
        """Single message-gate parameter shapes (no bias)."""
        return MappingProxyType(
            {
                "P": (self.gate_rank, self.gate_down_width),
                "F": (self.hidden_size, self.gate_rank),
                "G": (self.hidden_size, self.gate_rank),
            }
        )

    @property
    def stacked_gate_parameter_shapes(
        self,
    ) -> Mapping[str, tuple[int, ...]]:
        """Four-stream Q/K/V/MoE gate parameter shapes (no bias)."""
        return MappingProxyType(
            {
                "P": (4, self.gate_rank, self.gate_down_width),
                "F": (4, self.hidden_size, self.gate_rank),
                "G": (4, self.hidden_size, self.gate_rank),
            }
        )


CONTRACT: Final[LoopContract] = LoopContract()

# Convenient aliases used by tests, references and future kernels.
HIDDEN_SIZE: Final[int] = CONTRACT.hidden_size
GATE_RANK: Final[int] = CONTRACT.gate_rank
BLOCK_SIZE: Final[int] = CONTRACT.block_size
CORE_START: Final[int] = CONTRACT.core_start
CORE_END: Final[int] = CONTRACT.core_end
NUM_PASSES: Final[int] = CONTRACT.num_passes
NUM_PHYSICAL_LAYERS: Final[int] = CONTRACT.num_physical_layers
NUM_LOGICAL_VISITS: Final[int] = CONTRACT.num_logical_visits

NUM_QUERY_HEADS: Final[int] = CONTRACT.num_query_heads
NUM_KEY_VALUE_HEADS: Final[int] = CONTRACT.num_key_value_heads
HEAD_DIMENSION: Final[int] = CONTRACT.head_dimension
Q_WIDTH: Final[int] = CONTRACT.q_width
K_WIDTH: Final[int] = CONTRACT.k_width
V_WIDTH: Final[int] = CONTRACT.v_width
PACKED_QKV_WIDTH: Final[int] = CONTRACT.packed_qkv_width

CORE_LAYERS: Final[tuple[int, ...]] = tuple(
    range(CORE_START, CORE_END)
)
PRELUDE_LAYERS: Final[tuple[int, ...]] = tuple(range(0, CORE_START))
CODA_LAYERS: Final[tuple[int, ...]] = tuple(
    range(CORE_END, NUM_PHYSICAL_LAYERS)
)

class CrossPassStream(IntEnum):
    """Cross-pass reader streams in internal query order.

    Checkpoint reshaping must convert its stored order into this order once,
    at load time; kernels and references index queries only through this
    enumeration, never bare integer literals.
    """

    Q = 0
    K = 1
    V = 2
    MOE = 3


NUM_CROSS_PASS_STREAMS: Final[int] = len(CrossPassStream)

# Required cross-pass reader order.  Checkpoint conversion must reorder once
# during loading if the checkpoint stores a different order.
CROSS_PASS_QUERY_ORDER: Final[tuple[str, ...]] = CONTRACT.query_order
CROSS_PASS_QUERY_INDEX: Final[Mapping[str, int]] = MappingProxyType(
    {name: index for index, name in enumerate(CROSS_PASS_QUERY_ORDER)}
)

GATE_PARAMETER_SHAPES: Final[Mapping[str, tuple[int, ...]]] = (
    CONTRACT.gate_parameter_shapes
)
STACKED_GATE_PARAMETER_SHAPES: Final[Mapping[str, tuple[int, ...]]] = (
    CONTRACT.stacked_gate_parameter_shapes
)

def _as_int(name: str, value: int) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TypeError(
            f"{name} must be an integer, received {type(value).__name__}"
        ) from exc


def validate_layer(layer_idx: int) -> int:
    """Validate and return a physical layer index in ``[0, 23]``."""
    layer_idx = _as_int("layer_idx", layer_idx)
    if not 0 <= layer_idx < NUM_PHYSICAL_LAYERS:
        raise ValueError(
            f"layer_idx must be in [0, {NUM_PHYSICAL_LAYERS - 1}], "
            f"received {layer_idx}"
        )
    return layer_idx


def validate_pass(pass_idx: int) -> int:
    """Validate and return a zero-based pass index in ``[0, 2]``."""
    pass_idx = _as_int("pass_idx", pass_idx)
    if not 0 <= pass_idx < NUM_PASSES:
        raise ValueError(
            f"pass_idx must be in [0, {NUM_PASSES - 1}], "
            f"received {pass_idx}"
        )
    return pass_idx


def is_core_layer(layer_idx: int) -> bool:
    layer_idx = validate_layer(layer_idx)
    return CORE_START <= layer_idx < CORE_END


def validate_pass_for_layer(layer_idx: int, pass_idx: int) -> tuple[int, int]:
    """Validate a ``(layer, pass)`` pair.

    Recurrent passes 1 and 2 are only defined for core layers 6-17.
    """
    layer_idx = validate_layer(layer_idx)
    pass_idx = validate_pass(pass_idx)
    if pass_idx > 0 and not is_core_layer(layer_idx):
        raise ValueError(
            "recurrent passes may only run on core layers 6-17; "
            f"received layer_idx={layer_idx}, pass_idx={pass_idx}"
        )
    return layer_idx, pass_idx


def physical_layer_to_block(layer_idx: int) -> BlockId:
    """Return the physical block containing ``layer_idx``."""
    layer_idx = validate_layer(layer_idx)
    return BlockId(layer_idx // BLOCK_SIZE + 1)


# Entrance source list for block Bk (before any layer of the block runs):
#     [v0, B1 .. B(k-1)]                     (current residual = B(k-1))
# Later layers append the accumulating partial.  Layer 0 has no mix.
VISIBLE_SOURCE_COUNTS: Final[Mapping[int, int]] = MappingProxyType(
    {
        layer_idx: (
            physical_layer_to_block(layer_idx).value
            if layer_idx % BLOCK_SIZE == 0
            else physical_layer_to_block(layer_idx).value + 1
        )
        for layer_idx in range(NUM_PHYSICAL_LAYERS)
    }
)


def cache_index(layer_idx: int, pass_idx: int) -> int:
    """Return the cache/visit index for a valid physical-layer pass.

    Mapping (also the logical visit index):

    * pass 0: ``layer_idx`` (0-23)
    * pass 1: ``24 + layer_idx - 6`` (24-35)
    * pass 2: ``36 + layer_idx - 6`` (36-47)
    """
    layer_idx, pass_idx = validate_pass_for_layer(layer_idx, pass_idx)

    if pass_idx == 0:
        return layer_idx
    if pass_idx == 1:
        return 24 + (layer_idx - CORE_START)
    return 36 + (layer_idx - CORE_START)


def visible_source_count(
    layer_idx: int,
    *,
    active_has_updates: bool = False,
) -> int:
    """Return the AttnRes source count for a physical layer.

    By default this is the entrance-time count for the attention read:
    at a block's first layer the current residual is the previous block
    output (already the last completed source), so Bk starts with ``k``
    sources.  Later layers include the accumulating partial (``k + 1``).
    Pass ``active_has_updates=True`` for reads after an attention update
    in the first layer of a block (the MoE read), where the partial --
    now the attention output alone -- is a source.
    """
    layer_idx = validate_layer(layer_idx)
    if active_has_updates:
        return VISIBLE_SOURCE_COUNTS[layer_idx] + int(
            layer_idx % BLOCK_SIZE == 0
        )
    return VISIBLE_SOURCE_COUNTS[layer_idx]


def visible_source_names(
    layer_idx: int,
    *,
    active_has_updates: bool = False,
) -> tuple[str, ...]:
    """Return human-readable source names in read order."""
    layer_idx = validate_layer(layer_idx)
    block = physical_layer_to_block(layer_idx)
    completed = tuple(
        f"B{block_index}" for block_index in range(1, block.value)
    )
    include_active = (
        layer_idx % BLOCK_SIZE != 0 or active_has_updates
    )
    if not include_active:
        return ("v0", *completed)
    return ("v0", *completed, f"active_{block.name}")


def core_visit_pairs() -> tuple[tuple[int, int], ...]:
    """Return core ``(layer, pass)`` pairs for all three passes."""
    return tuple(
        (layer_idx, pass_idx)
        for pass_idx in range(NUM_PASSES)
        for layer_idx in CORE_LAYERS
    )


def physical_layer_index_table() -> tuple[int, ...]:
    """Physical layer for every logical visit index 0-47.

    The logical visit index is the cache index, not execution order.
    """
    table = [0] * NUM_LOGICAL_VISITS
    for layer_idx in range(NUM_PHYSICAL_LAYERS):
        table[cache_index(layer_idx, 0)] = layer_idx
    for pass_idx in (1, 2):
        for layer_idx in CORE_LAYERS:
            table[cache_index(layer_idx, pass_idx)] = layer_idx
    return tuple(table)


def pass_index_table() -> tuple[int, ...]:
    """Pass index for every logical visit index 0-47."""
    table = [0] * NUM_LOGICAL_VISITS
    for layer_idx in range(NUM_PHYSICAL_LAYERS):
        table[cache_index(layer_idx, 0)] = 0
    for pass_idx in (1, 2):
        for layer_idx in CORE_LAYERS:
            table[cache_index(layer_idx, pass_idx)] = pass_idx
    return tuple(table)


__all__ = [
    "BLOCK_SIZE",
    "BlockId",
    "CODA_LAYERS",
    "CONTRACT",
    "CORE_END",
    "CORE_LAYERS",
    "CORE_START",
    "CROSS_PASS_QUERY_INDEX",
    "CROSS_PASS_QUERY_ORDER",
    "CrossPassStream",
    "GATE_PARAMETER_SHAPES",
    "GATE_RANK",
    "HEAD_DIMENSION",
    "HIDDEN_SIZE",
    "K_WIDTH",
    "LoopContract",
    "NUM_CROSS_PASS_STREAMS",
    "NUM_KEY_VALUE_HEADS",
    "NUM_LOGICAL_VISITS",
    "NUM_PASSES",
    "NUM_PHYSICAL_LAYERS",
    "NUM_QUERY_HEADS",
    "PACKED_QKV_WIDTH",
    "PRELUDE_LAYERS",
    "Q_WIDTH",
    "STACKED_GATE_PARAMETER_SHAPES",
    "V_WIDTH",
    "VISIBLE_SOURCE_COUNTS",
    "cache_index",
    "core_visit_pairs",
    "is_core_layer",
    "pass_index_table",
    "physical_layer_index_table",
    "physical_layer_to_block",
    "validate_layer",
    "validate_pass",
    "validate_pass_for_layer",
    "visible_source_count",
    "visible_source_names",
]
