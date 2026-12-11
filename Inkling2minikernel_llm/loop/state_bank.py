"""Reference state bank for the Inkling 2 Mini loop.

The state bank owns the tensors that are *outside* the per-layer weights:

* ``v0``: the normalised token embedding, read-only for the whole loop;
* the completed current-pass block sums ``B1`` .. ``B4``;
* the active block sum for the block currently executing;
* the frozen previous-pass ``B2`` / ``B3`` message bank.

The class intentionally uses out-of-place additions and snapshots at block
boundaries.  A completed block sum therefore never aliases the active
accumulator, and the frozen previous-pass bank never aliases a tensor that a
later pass can mutate.

Storage semantics
-----------------
The block sums are *sums*, not means.  They are stored in the input dtype;
normalisation is performed by the cross-pass reader when the messages are
consumed.

Source semantics
----------------
Real-model semantics (llama.cpp/splash): the partial state is the
current residual stream.  Before a block's first layer it equals the
previous block's output (not yet stacked), so the attention source list
is ``[v0, B1, ..., B(k-1)]``; after that layer's attention output the
partial (attention output alone at a boundary) joins the list.  Layer 0
has no attention mix.  Entrance counts: B1 1/2, B2 2/3, B3 3/4, B4 4/5.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .contract import (
    CONTRACT,
    BlockId,
    NUM_PASSES,
    physical_layer_to_block,
    validate_pass_for_layer,
    visible_source_count as _visible_source_count,
    visible_source_names as _visible_source_names,
)

_ALLOWED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)


def _validate_state_tensor(
    tensor: torch.Tensor,
    name: str,
    *,
    reference: torch.Tensor | None = None,
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")

    if tensor.ndim != 2:
        raise ValueError(
            f"{name} must have shape [num_tokens, hidden_size]"
        )

    if tensor.shape[1] != CONTRACT.hidden_size:
        raise ValueError(
            f"{name} must have hidden size {CONTRACT.hidden_size}, "
            f"received {tensor.shape[1]}"
        )

    if tensor.shape[0] <= 0:
        raise ValueError(f"{name} must contain at least one token")

    if tensor.dtype not in _ALLOWED_DTYPES:
        raise TypeError(
            f"{name} must use FP16, BF16 or FP32, "
            f"received {tensor.dtype}"
        )

    if tensor.stride(-1) != 1:
        raise ValueError(
            f"{name} must be contiguous along the hidden dimension"
        )

    if reference is not None:
        if tensor.shape[0] != reference.shape[0]:
            raise ValueError(
                f"{name} must have the same token count as v0"
            )
        if tensor.device != reference.device:
            raise ValueError(
                f"{name} and v0 must be on the same device"
            )
        if tensor.dtype != reference.dtype:
            raise TypeError(
                f"{name} and v0 must use the same dtype"
            )

    return tensor


def _snapshot(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().clone(memory_format=torch.contiguous_format)


@dataclass(frozen=True, slots=True)
class FrozenPassMessages:
    """Read-only previous-pass B2/B3 message sums.

    The tensors are snapshots owned by this object.  State-bank transitions
    never write to them.  Callers must treat them as read-only; the
    cross-pass reader only loads them.
    """

    b2: torch.Tensor
    b3: torch.Tensor

    def __post_init__(self) -> None:
        _validate_state_tensor(self.b2, "previous_b2")
        _validate_state_tensor(self.b3, "previous_b3", reference=self.b2)

    def clone(self) -> "FrozenPassMessages":
        return FrozenPassMessages(
            _snapshot(self.b2),
            _snapshot(self.b3),
        )


class LoopStateBank:
    """Mutable loop state with explicit pass/block transitions.

    Use :meth:`start_core_pass` for a fresh core pass.  The bank starts at
    the first core layer (physical layer 6) with B1 already completed and a
    zero active B2 accumulator.
    """

    def __init__(self, v0: torch.Tensor) -> None:
        _validate_state_tensor(v0, "v0")

        self._v0 = _snapshot(v0)
        self._completed: list[torch.Tensor] = []
        self._active_block: BlockId | None = BlockId.B1
        self._active_sum = torch.zeros_like(self._v0)
        self._active_updates = 0
        self._previous: FrozenPassMessages | None = None
        self._pass_idx: int | None = None

    # ------------------------------------------------------------------
    # Construction and pass transitions
    # ------------------------------------------------------------------
    @classmethod
    def start_core_pass(
        cls,
        v0: torch.Tensor,
        b1: torch.Tensor,
        pass_idx: int,
        previous: FrozenPassMessages | None = None,
    ) -> "LoopStateBank":
        """Create state for core pass ``pass_idx`` (zero based).

        Pass 0 must not receive a previous-pass bank.  Passes 1 and 2 must
        receive the frozen bank produced by the preceding pass.
        """
        validate_pass_for_layer(CONTRACT.core_start, pass_idx)

        if pass_idx == 0 and previous is not None:
            raise ValueError(
                "core pass 0 has no previous-pass message bank"
            )
        if pass_idx > 0 and previous is None:
            raise ValueError(
                f"core pass {pass_idx} requires the previous-pass bank"
            )

        state = cls(v0)
        _validate_state_tensor(b1, "b1", reference=state._v0)
        state._completed = [_snapshot(b1)]
        state._active_block = BlockId.B2
        state._active_sum = torch.zeros_like(state._v0)
        state._active_updates = 0
        state._pass_idx = pass_idx

        if previous is not None:
            state._previous = previous.clone()

        return state

    def start_next_core_pass(self) -> "LoopStateBank":
        """Finish this core pass and return a reset state for the next one."""
        if self._pass_idx is None:
            raise RuntimeError(
                "start_next_core_pass requires a core-pass state"
            )
        if self._pass_idx + 1 >= NUM_PASSES:
            raise RuntimeError("core pass 3 has no successor")

        frozen = self.finish_core_pass()
        return type(self).start_core_pass(
            self._v0,
            self._completed[0],
            self._pass_idx + 1,
            frozen,
        )

    # ------------------------------------------------------------------
    # Read-only views
    # ------------------------------------------------------------------
    @property
    def pass_idx(self) -> int | None:
        return self._pass_idx

    @property
    def v0(self) -> torch.Tensor:
        """Normalised token embedding.  Treat as read-only."""
        return self._v0

    @property
    def completed_blocks(self) -> tuple[torch.Tensor, ...]:
        """Completed current-pass block sums B1..B4.

        The returned tuple is a snapshot of the list container; the tensors
        themselves are owned by the bank and must be treated as read-only.
        """
        return tuple(self._completed)

    @property
    def active_block(self) -> BlockId | None:
        return self._active_block

    @property
    def active_sum(self) -> torch.Tensor:
        """Current active block sum.  Treat as read-only."""
        return self._active_sum

    @property
    def active_updates(self) -> int:
        """Number of layers that have contributed to the active sum."""
        return self._active_updates

    @property
    def previous_messages(self) -> FrozenPassMessages | None:
        return self._previous

    @property
    def previous_b2(self) -> torch.Tensor | None:
        if self._previous is None:
            return None
        return self._previous.b2

    @property
    def previous_b3(self) -> torch.Tensor | None:
        if self._previous is None:
            return None
        return self._previous.b3

    # ------------------------------------------------------------------
    # Accumulation
    # ------------------------------------------------------------------
    def update_active_sum(
        self,
        update: torch.Tensor,
        *,
        layer_idx: int,
    ) -> None:
        """Add one layer's contribution to the active block sum.

        ``layer_idx`` must belong to the block currently executing.  The
        addition is out-of-place so previously returned snapshots and the
        frozen previous-pass bank are never mutated.
        """
        if self._active_block is None:
            raise RuntimeError(
                "cannot update the active sum after B4 has completed"
            )

        _validate_state_tensor(
            update,
            "update",
            reference=self._v0,
        )

        layer_block = physical_layer_to_block(layer_idx)
        if layer_block != self._active_block:
            raise ValueError(
                f"layer {layer_idx} belongs to {layer_block.name}, "
                f"but the active block is {self._active_block.name}"
            )

        # Out-of-place: no alias with the previous active sum.
        self._active_sum = self._active_sum + update
        self._active_updates += 1

    # ------------------------------------------------------------------
    # Block boundaries
    # ------------------------------------------------------------------
    def complete_active_block(self) -> torch.Tensor:
        """Append the active sum, zero it and advance the block pointer.

        Returns a snapshot of the completed sum.
        """
        if self._active_block is None:
            raise RuntimeError("no active block to complete")

        completed = _snapshot(self._active_sum)
        self._completed.append(completed)

        if self._active_block == BlockId.B4:
            self._active_block = None
        else:
            self._active_block = BlockId(self._active_block.value + 1)

        self._active_sum = torch.zeros_like(self._v0)
        self._active_updates = 0
        return _snapshot(completed)

    def complete_b2(self) -> torch.Tensor:
        if self._active_block != BlockId.B2:
            raise RuntimeError("complete_b2 called outside B2")
        return self.complete_active_block()

    def complete_b3(self) -> torch.Tensor:
        if self._active_block != BlockId.B3:
            raise RuntimeError("complete_b3 called outside B3")
        return self.complete_active_block()

    def finish_core_pass(self) -> FrozenPassMessages:
        """Freeze the completed B2/B3 sums for the next pass.

        The caller normally invokes :meth:`complete_b3` first.  This method
        does not append anything and never mutates the completed tensors.
        """
        if self._pass_idx is None:
            raise RuntimeError(
                "finish_core_pass requires a core-pass state"
            )
        if len(self._completed) != 3:
            raise RuntimeError(
                "finish_core_pass requires completed B1, B2 and B3"
            )

        return FrozenPassMessages(
            _snapshot(self._completed[1]),
            _snapshot(self._completed[2]),
        )

    # ------------------------------------------------------------------
    # Current-depth source construction
    # ------------------------------------------------------------------
    def _require_active_layer(self, layer_idx: int) -> BlockId:
        if self._active_block is None:
            raise RuntimeError("no block is currently executing")

        layer_block = physical_layer_to_block(layer_idx)
        if layer_block != self._active_block:
            raise ValueError(
                f"layer {layer_idx} belongs to {layer_block.name}, "
                f"but the active block is {self._active_block.name}"
            )
        return layer_block

    def visible_sources(self, layer_idx: int) -> torch.Tensor:
        """Return the current source list as ``[T, S, d]``.

        The active partial is included only after at least one layer of
        the block has updated it; at a block's first layer the current
        residual is the previous completed block (already listed).
        """
        block = self._require_active_layer(layer_idx)

        expected_completed = block.value - 1
        if len(self._completed) != expected_completed:
            raise RuntimeError(
                f"{block.name} requires {expected_completed} completed "
                f"blocks, found {len(self._completed)}"
            )

        sources = [self._v0, *self._completed]
        if self._active_updates > 0:
            sources.append(self._active_sum)

        expected_count = self.current_source_count(layer_idx)
        if len(sources) != expected_count:
            raise AssertionError(
                "source-count contract violated: "
                f"expected {expected_count}, built {len(sources)}"
            )

        return torch.stack(sources, dim=1)

    def current_source_count(self, layer_idx: int) -> int:
        """Return the number of sources visible right now."""
        self._require_active_layer(layer_idx)
        return _visible_source_count(
            layer_idx,
            active_has_updates=self._active_updates > 0,
        )

    def visible_source_count(self, layer_idx: int) -> int:
        """Alias for :meth:`current_source_count` kept for the reference API."""
        return self.current_source_count(layer_idx)

    def visible_source_names(self, layer_idx: int) -> tuple[str, ...]:
        """Return source names for the current state, in read order."""
        self._require_active_layer(layer_idx)
        return _visible_source_names(
            layer_idx,
            active_has_updates=self._active_updates > 0,
        )

    def __repr__(self) -> str:
        completed = len(self._completed)
        active = (
            self._active_block.name
            if self._active_block is not None
            else "none"
        )
        has_previous = self._previous is not None
        return (
            "LoopStateBank("
            f"pass_idx={self._pass_idx}, "
            f"completed={completed}, "
            f"active_block={active}, "
            f"active_updates={self._active_updates}, "
            f"previous_bank={has_previous})"
        )


class StaticLoopStateBank:
    """Graph-capturable state bank over preallocated static buffers.

    Same transition semantics as :class:`LoopStateBank`, but every tensor
    is allocated once and updated in place (``add_``/``copy_``/``zero_``),
    and ``v0`` is shared rather than cloned across pass transitions.
    A full executor schedule over this bank can therefore be captured
    into a CUDA graph: replay re-executes the in-place updates on the
    same buffers.  The caller owns ``v0`` and must pass the same tensor
    object for the bank's lifetime; the bank never writes to it.
    """

    def __init__(self, v0: torch.Tensor) -> None:
        _validate_state_tensor(v0, "v0")
        self._v0 = v0
        self._completed_buffers = [
            torch.zeros_like(v0) for _ in range(4)
        ]
        self._completed_count = 0
        self._active_sum = torch.zeros_like(v0)
        self._prev_b2 = torch.zeros_like(v0)
        self._prev_b3 = torch.zeros_like(v0)
        self._active_block: BlockId | None = BlockId.B1
        self._active_updates = 0
        self._pass_idx: int | None = None

    def reset(self) -> None:
        """Zero all buffers and return to the prelude start state."""
        for buffer in self._completed_buffers:
            buffer.zero_()
        self._prev_b2.zero_()
        self._prev_b3.zero_()
        self._active_sum.zero_()
        self._completed_count = 0
        self._active_block = BlockId.B1
        self._active_updates = 0
        self._pass_idx = None

    # -- read-only views -------------------------------------------------
    @property
    def v0(self) -> torch.Tensor:
        return self._v0

    @property
    def pass_idx(self) -> int | None:
        return self._pass_idx

    @property
    def active_block(self) -> BlockId | None:
        return self._active_block

    @property
    def active_sum(self) -> torch.Tensor:
        return self._active_sum

    @property
    def active_updates(self) -> int:
        return self._active_updates

    @property
    def completed_blocks(self) -> tuple[torch.Tensor, ...]:
        return tuple(self._completed_buffers[: self._completed_count])

    @property
    def previous_messages(self) -> FrozenPassMessages | None:
        if not self._pass_idx:
            return None
        return FrozenPassMessages(self._prev_b2, self._prev_b3)

    @property
    def previous_b2(self) -> torch.Tensor | None:
        return self._prev_b2 if self._pass_idx else None

    @property
    def previous_b3(self) -> torch.Tensor | None:
        return self._prev_b3 if self._pass_idx else None

    # -- transitions -----------------------------------------------------
    def begin_core_pass(self) -> "StaticLoopStateBank":
        """Prelude-to-core transition after B1 completes (pass_idx -> 0)."""
        if self._pass_idx is not None:
            raise RuntimeError("begin_core_pass called twice")
        if self._completed_count != 1 or self._active_block != BlockId.B2:
            raise RuntimeError(
                "begin_core_pass requires completed B1 and active B2"
            )
        self._pass_idx = 0
        return self

    def start_next_core_pass(self) -> "StaticLoopStateBank":
        if self._pass_idx is None:
            raise RuntimeError(
                "start_next_core_pass requires a core-pass state"
            )
        if self._pass_idx + 1 >= NUM_PASSES:
            raise RuntimeError("core pass 3 has no successor")
        self.finish_core_pass()
        self._completed_buffers[1].zero_()
        self._completed_buffers[2].zero_()
        self._completed_count = 1
        self._active_sum.zero_()
        self._active_updates = 0
        self._active_block = BlockId.B2
        self._pass_idx += 1
        return self

    def finish_core_pass(self) -> FrozenPassMessages:
        if self._pass_idx is None:
            raise RuntimeError(
                "finish_core_pass requires a core-pass state"
            )
        if self._completed_count != 3:
            raise RuntimeError(
                "finish_core_pass requires completed B1, B2 and B3"
            )
        self._prev_b2.copy_(self._completed_buffers[1])
        self._prev_b3.copy_(self._completed_buffers[2])
        return FrozenPassMessages(self._prev_b2, self._prev_b3)

    def complete_active_block(self) -> torch.Tensor:
        if self._active_block is None:
            raise RuntimeError("no active block to complete")
        slot = self._completed_buffers[self._completed_count]
        slot.copy_(self._active_sum)
        self._completed_count += 1
        if self._active_block == BlockId.B4:
            self._active_block = None
        else:
            self._active_block = BlockId(self._active_block.value + 1)
        self._active_sum.zero_()
        self._active_updates = 0
        return slot

    def complete_b2(self) -> torch.Tensor:
        if self._active_block != BlockId.B2:
            raise RuntimeError("complete_b2 called outside B2")
        return self.complete_active_block()

    def complete_b3(self) -> torch.Tensor:
        if self._active_block != BlockId.B3:
            raise RuntimeError("complete_b3 called outside B3")
        return self.complete_active_block()

    def update_active_sum(self, update: torch.Tensor, *, layer_idx: int) -> None:
        _validate_state_tensor(update, "update", reference=self._v0)
        if self._active_block is None:
            raise RuntimeError(
                "cannot update the active sum after B4 has completed"
            )
        layer_block = physical_layer_to_block(layer_idx)
        if layer_block != self._active_block:
            raise ValueError(
                f"layer {layer_idx} belongs to {layer_block.name}, "
                f"but the active block is {self._active_block.name}"
            )
        self._active_sum.add_(update)
        self._active_updates += 1

    # -- sources ----------------------------------------------------------
    def _require_active_layer(self, layer_idx: int) -> BlockId:
        if self._active_block is None:
            raise RuntimeError("no block is currently executing")
        layer_block = physical_layer_to_block(layer_idx)
        if layer_block != self._active_block:
            raise ValueError(
                f"layer {layer_idx} belongs to {layer_block.name}, "
                f"but the active block is {self._active_block.name}"
            )
        return layer_block

    def visible_sources(self, layer_idx: int) -> torch.Tensor:
        block = self._require_active_layer(layer_idx)
        expected_completed = block.value - 1
        if self._completed_count != expected_completed:
            raise RuntimeError(
                f"{block.name} requires {expected_completed} completed "
                f"blocks, found {self._completed_count}"
            )
        sources = [
            self._v0,
            *self._completed_buffers[: self._completed_count],
        ]
        if self._active_updates > 0:
            sources.append(self._active_sum)
        return torch.stack(sources, dim=1)

    def current_source_count(self, layer_idx: int) -> int:
        self._require_active_layer(layer_idx)
        return _visible_source_count(
            layer_idx,
            active_has_updates=self._active_updates > 0,
        )

    def visible_source_count(self, layer_idx: int) -> int:
        return self.current_source_count(layer_idx)

    def visible_source_names(self, layer_idx: int) -> tuple[str, ...]:
        self._require_active_layer(layer_idx)
        return _visible_source_names(
            layer_idx,
            active_has_updates=self._active_updates > 0,
        )

    def __repr__(self) -> str:
        active = (
            self._active_block.name
            if self._active_block is not None
            else "none"
        )
        return (
            "StaticLoopStateBank("
            f"pass_idx={self._pass_idx}, "
            f"completed={self._completed_count}, "
            f"active_block={active}, "
            f"active_updates={self._active_updates})"
        )


# Short alias for callers that use the module name as the class name.
StateBank = LoopStateBank

__all__ = [
    "FrozenPassMessages",
    "LoopStateBank",
    "StateBank",
    "StaticLoopStateBank",
]
