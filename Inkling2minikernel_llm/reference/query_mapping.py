"""Checkpoint query-order conversion for cross-pass reader queries.

Status: **VERIFIED for the GGUF (``inkling2_loop``) layout** as of
2026-12-10 by header inspection of the real Q8_0 file plus the
llama.cpp converter packing
``query_i = stack(q[2i], kv[2i], kv[2i+1], q[2i+1])`` = (Q, K, V, FFN).
The raw HF tensor names were as reported:

* ``middle_cycle_cross_pass_queries``
* ``middle_cycle_cross_pass_kv_queries``

Do **not** assume the two tensors concatenate into ``[Q, K, V, MOE]`` in
any particular order.  This module therefore refuses to guess: the caller
(loader) must declare, per raw tensor, which internal stream each raw
stream slot holds (:class:`RawQueryLayout`), based on inspection of the
actual checkpoint.  Conversion then places every raw slice by
:class:`loop.contract.CrossPassStream` index into the internal tensor of
shape ``[12, 4, 2304]`` (core-local layers 0-11 × Q/K/V/MOE × hidden),
validating that the declared layouts partition the four streams exactly
once.

The GGUF loader (`reference/gguf_loader.py`) stacks the per-layer
``loop_msg_query`` tensors and converts them through the declared
layout machinery above; a checkpoint-backed smoke test runs when
``INKLING_GGUF_PATH`` is set.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Final, Mapping, Sequence

import torch

from loop.contract import (
    CONTRACT,
    CORE_LAYERS,
    NUM_CROSS_PASS_STREAMS,
    CrossPassStream,
    is_core_layer,
    validate_layer,
    validate_pass_for_layer,
)

CHECKPOINT_MAPPING_STATUS: Final[str] = (
    "VERIFIED (GGUF inkling2_loop layout, 2026-12-10)"
)

RAW_QUERY_TENSOR_NAMES: Final[tuple[str, str]] = (
    "middle_cycle_cross_pass_queries",
    "middle_cycle_cross_pass_kv_queries",
)

NUM_CORE_LOCAL_LAYERS: Final[int] = len(CORE_LAYERS)

INTERNAL_QUERY_SHAPE: Final[tuple[int, int, int]] = (
    NUM_CORE_LOCAL_LAYERS,
    NUM_CROSS_PASS_STREAMS,
    CONTRACT.hidden_size,
)


def _as_index(name: str, value: int) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise TypeError(
            f"{name} must be an integer, received {type(value).__name__}"
        ) from exc


@dataclass(frozen=True, slots=True)
class RawQueryLayout:
    """Declared layout of one raw checkpoint query tensor.

    Parameters
    ----------
    tensor_name:
        Exact checkpoint tensor name, e.g.
        ``middle_cycle_cross_pass_queries``.
    stream_order:
        ``stream_order[i]`` is the internal stream held by raw stream
        slot ``i`` of this tensor.  Must be declared from the actual
        checkpoint; never inferred from the tensor name.
    layer_axis:
        Axis carrying the 12 core-local layers in the raw tensor
        (0 or 1).  Declared, not assumed.
    """

    tensor_name: str
    stream_order: tuple[CrossPassStream, ...]
    layer_axis: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.tensor_name, str) or not self.tensor_name:
            raise ValueError("tensor_name must be a non-empty string")

        if isinstance(self.stream_order, CrossPassStream):
            streams = (self.stream_order,)
        else:
            try:
                streams = tuple(self.stream_order)
            except TypeError as exc:
                raise TypeError(
                    "stream_order must be a sequence of CrossPassStream"
                ) from exc

        if len(streams) == 0:
            raise ValueError("stream_order must not be empty")

        coerced: list[CrossPassStream] = []
        for stream in streams:
            if isinstance(stream, bool):
                raise TypeError("stream_order entries must be CrossPassStream")
            try:
                coerced.append(CrossPassStream(stream))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"invalid cross-pass stream {stream!r}"
                ) from exc

        if len(set(coerced)) != len(coerced):
            raise ValueError(
                f"duplicate streams in layout for {self.tensor_name}: "
                f"{tuple(s.name for s in coerced)}"
            )

        object.__setattr__(self, "stream_order", tuple(coerced))

        layer_axis = _as_index("layer_axis", self.layer_axis)
        if layer_axis not in (0, 1):
            raise ValueError(
                f"layer_axis must be 0 or 1, received {layer_axis}"
            )
        object.__setattr__(self, "layer_axis", layer_axis)


def core_local_to_physical_layer(core_local_idx: int) -> int:
    """Map a core-local layer index (0-11) to a physical layer (6-17)."""
    core_local_idx = _as_index("core_local_idx", core_local_idx)
    if not 0 <= core_local_idx < NUM_CORE_LOCAL_LAYERS:
        raise ValueError(
            f"core_local_idx must be in [0, {NUM_CORE_LOCAL_LAYERS - 1}], "
            f"received {core_local_idx}"
        )
    return CORE_LAYERS[core_local_idx]


def physical_to_core_local_layer(layer_idx: int) -> int:
    """Map a physical core layer (6-17) to its core-local index (0-11)."""
    layer_idx = validate_layer(layer_idx)
    if not is_core_layer(layer_idx):
        raise ValueError(
            f"layer_idx {layer_idx} is not a core layer (6-17)"
        )
    return layer_idx - CORE_LAYERS[0]


def convert_raw_queries(
    raw_tensors: Mapping[str, torch.Tensor],
    layouts: Sequence[RawQueryLayout],
) -> torch.Tensor:
    """Convert declared raw checkpoint query tensors to internal order.

    Parameters
    ----------
    raw_tensors:
        Mapping of checkpoint tensor name to tensor.  Extra entries are
        ignored (the full state dict may be passed).
    layouts:
        One :class:`RawQueryLayout` per raw tensor to convert.  Together
        they must partition the four streams exactly once; concatenation
        order is never assumed.

    Returns
    -------
    torch.Tensor
        ``[12, 4, 2304]`` in core-local layer order and Q/K/V/MOE stream
        order, with the dtype/device of the raw tensors.
    """
    layouts = tuple(layouts)
    if len(layouts) == 0:
        raise ValueError("at least one RawQueryLayout is required")

    declared_streams = [
        stream for layout in layouts for stream in layout.stream_order
    ]
    if sorted(int(s) for s in declared_streams) != list(
        range(NUM_CROSS_PASS_STREAMS)
    ):
        raise ValueError(
            "declared layouts must partition the four streams "
            f"{[s.name for s in CrossPassStream]} exactly once; declared: "
            f"{[s.name for s in declared_streams]}"
        )

    normalised: list[tuple[RawQueryLayout, torch.Tensor]] = []
    reference_dtype: torch.dtype | None = None
    reference_device: torch.device | None = None

    for layout in layouts:
        if layout.tensor_name not in raw_tensors:
            raise ValueError(
                f"raw tensor {layout.tensor_name!r} not present"
            )
        tensor = raw_tensors[layout.tensor_name]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"raw tensor {layout.tensor_name!r} must be a torch.Tensor"
            )
        if tensor.ndim != 3:
            raise ValueError(
                f"raw tensor {layout.tensor_name!r} must be rank 3 "
                f"([layers, streams, hidden] up to layer-axis move), "
                f"received shape {tuple(tensor.shape)}"
            )

        if reference_dtype is None:
            reference_dtype = tensor.dtype
            reference_device = tensor.device
        else:
            if tensor.dtype != reference_dtype:
                raise TypeError(
                    "all raw query tensors must use the same dtype"
                )
            if tensor.device != reference_device:
                raise ValueError(
                    "all raw query tensors must be on the same device"
                )

        moved = tensor.movedim(layout.layer_axis, 0)
        expected_second = len(layout.stream_order)
        if moved.shape[0] != NUM_CORE_LOCAL_LAYERS:
            raise ValueError(
                f"raw tensor {layout.tensor_name!r} layer axis must have "
                f"{NUM_CORE_LOCAL_LAYERS} core-local layers, received "
                f"{moved.shape[0]}"
            )
        if moved.shape[1] != expected_second:
            raise ValueError(
                f"raw tensor {layout.tensor_name!r} stream axis must have "
                f"{expected_second} entries for its declared layout, "
                f"received {moved.shape[1]}"
            )
        if moved.shape[2] != CONTRACT.hidden_size:
            raise ValueError(
                f"raw tensor {layout.tensor_name!r} hidden size must be "
                f"{CONTRACT.hidden_size}, received {moved.shape[2]}"
            )

        normalised.append((layout, moved))

    assert reference_dtype is not None and reference_device is not None

    internal = torch.empty(
        INTERNAL_QUERY_SHAPE,
        dtype=reference_dtype,
        device=reference_device,
    )

    for layout, moved in normalised:
        for raw_stream_idx, stream in enumerate(layout.stream_order):
            internal[:, int(stream), :] = moved[:, raw_stream_idx, :]

    return internal


def queries_for_visit(
    internal_queries: torch.Tensor,
    layer_idx: int,
    pass_idx: int,
) -> torch.Tensor:
    """Return the ``[4, 2304]`` internal queries for one core visit.

    The cross-pass queries are per physical core layer and do not depend
    on the pass; ``pass_idx`` is validated against the loop schedule
    (recurrent passes only on core layers) so visit-level callers cannot
    silently query a non-core recurrent visit.
    """
    validate_pass_for_layer(layer_idx, pass_idx)

    if not isinstance(internal_queries, torch.Tensor):
        raise TypeError("internal_queries must be a torch.Tensor")

    if tuple(internal_queries.shape) != INTERNAL_QUERY_SHAPE:
        raise ValueError(
            f"internal_queries must have shape {INTERNAL_QUERY_SHAPE}, "
            f"received {tuple(internal_queries.shape)}"
        )

    core_local_idx = physical_to_core_local_layer(layer_idx)
    return internal_queries[core_local_idx]


__all__ = [
    "CHECKPOINT_MAPPING_STATUS",
    "INTERNAL_QUERY_SHAPE",
    "NUM_CORE_LOCAL_LAYERS",
    "RAW_QUERY_TENSOR_NAMES",
    "RawQueryLayout",
    "convert_raw_queries",
    "core_local_to_physical_layer",
    "physical_to_core_local_layer",
    "queries_for_visit",
]
