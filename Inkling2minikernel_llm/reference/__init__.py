"""Independent PyTorch references for loop-aware Inkling 2 Mini operations."""

from .attnres_read_reference import attnres_read_reference
from .checkpoint_inspect import inspect_checkpoint
from .cross_pass_read_reference import cross_pass_read_reference
from .gguf_loader import (
    GGUFLoader,
    load_core_msg_queries,
    load_gate_weights,
)
from .message_gate_reference import message_gate_reference
from .model_reference import ExecutorPortAdapter, InklingModelReference
from .query_mapping import (
    CHECKPOINT_MAPPING_STATUS,
    INTERNAL_QUERY_SHAPE,
    NUM_CORE_LOCAL_LAYERS,
    RAW_QUERY_TENSOR_NAMES,
    RawQueryLayout,
    convert_raw_queries,
    core_local_to_physical_layer,
    physical_to_core_local_layer,
    queries_for_visit,
)

__all__ = [
    "CHECKPOINT_MAPPING_STATUS",
    "ExecutorPortAdapter",
    "GGUFLoader",
    "INTERNAL_QUERY_SHAPE",
    "InklingModelReference",
    "NUM_CORE_LOCAL_LAYERS",
    "RAW_QUERY_TENSOR_NAMES",
    "RawQueryLayout",
    "attnres_read_reference",
    "convert_raw_queries",
    "core_local_to_physical_layer",
    "cross_pass_read_reference",
    "inspect_checkpoint",
    "load_core_msg_queries",
    "load_gate_weights",
    "message_gate_reference",
    "physical_to_core_local_layer",
    "queries_for_visit",
]
