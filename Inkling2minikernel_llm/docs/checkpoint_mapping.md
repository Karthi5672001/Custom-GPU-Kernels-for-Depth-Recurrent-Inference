# Checkpoint Mapping

> **Cross-pass query mapping status: CONTRACTUAL, NOT CHECKPOINT-VERIFIED.**
> No checkpoint weights exist in this repository, so the raw query tensor
> shapes and stream orderings below have not been inspected. Everything in
> the cross-pass section is a declared contract for the loader to confirm
> against real weights — not a verified description of a checkpoint.

No loop checkpoint has been loaded or converted yet. This file records the
mapping rules that must be confirmed before integration.

## Cross-pass reader queries

Internal (target) order, indexed only through
`loop.contract.CrossPassStream`:

```text
Q = 0, K = 1, V = 2, MOE = 3
```

Internal tensor shape after conversion:

```text
[12, 4, 2304]   # core-local layers 0-11 × streams × hidden
```

### Reported raw tensors

The raw checkpoint reportedly stores two tensors:

| Raw tensor name | Raw shape | Layer dimension | Raw stream ordering |
|---|---|---|---|
| `middle_cycle_cross_pass_queries` | **unknown** | **unknown** | **unknown** |
| `middle_cycle_cross_pass_kv_queries` | **unknown** | **unknown** | **unknown** |

Do not assume the two tensors concatenate into `[Q, K, V, MOE]` in either
order, and do not infer stream membership from the tensor names (e.g. that
the `_kv_` tensor holds K/V). Until weights are inspected, every entry
above except the names themselves is unverified.

### Conversion contract (`reference/query_mapping.py`)

Conversion is explicit and declaration-driven:

1. The loader inspects the real checkpoint and declares, per raw tensor, a
   `RawQueryLayout`: exact tensor name, the internal stream held by each
   raw stream slot, and which axis (0 or 1) carries the 12 core-local
   layers.
2. `convert_raw_queries()` validates that the declared layouts partition
   the four streams exactly once, checks shapes (`12` layers, declared
   stream count, hidden 2304) and dtype/device consistency, then places
   each raw slice at its `CrossPassStream` index. No concatenation order
   is assumed anywhere.
3. The result is `[12, 4, 2304]` in core-local layer order.

### Layer mapping

```text
core-local 0..11  <->  physical 6..17
physical = core-local + 6
```

| Core-local | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Physical | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |

The internal queries are per physical core layer and identical across
passes 1-3 (`queries_for_visit` still validates the visit schedule).

### Open questions for first checkpoint inspection

- Exact rank/shape of each raw tensor; which axis is the layer axis.
- Which streams each tensor holds, and in what raw slot order.
- Dtype and device of the stored tensors.
- Whether any tensor is shared/broadcast across layers instead of
  per-layer (shape would show it).

Until these are answered from real weights, the status stays
**CONTRACTUAL, NOT CHECKPOINT-VERIFIED**, and the cross-pass reference /
kernel work uses synthetic queries already in `[Q, K, V, MOE]` order.

Inspection tooling is ready (`reference/checkpoint_inspect.py`):
`python -m reference.checkpoint_inspect <path>` prints all tensor
names/shapes/dtypes and the cross-pass query candidates for both
safetensors and GGUF files, without loading tensor data.

## Message-gate weights

No bias is present.

```text
P: [64, 4608]   = [gate_rank, 2 * hidden_size]
F: [2304, 64]   = [hidden_size, gate_rank]
G: [2304, 64]   = [hidden_size, gate_rank]
```

`P` consumes `concat(norm(x), norm(m))` in that order. Swapping the two halves
is not permitted.

## QKV projection weights

The validated baseline uses the mathematical GEMM layout:

```text
W_Q: [2304, 3072]
W_K: [2304, 1024]
W_V: [2304, 1024]
```

This is the transpose of PyTorch `Linear.weight`. The existing
`create_packed_weight()` helper performs this conversion for the common-input
packed path. The loop-aware path must apply the same orientation per stream.

## Stream-specific post-gate RMSNorm

The loop path needs stream-specific learned RMSNorm weights for Q, K and V.
Full-attention layers 11 and 17 may expose different module names from
sliding-window layers. Preserve the exact checkpoint names rather than
inferring a shared weight.

## Stop conditions

Stop and request review if:

* the query order in the checkpoint cannot be confirmed;
* gate weight orientation is ambiguous;
* a bias appears in a gate;
* Q/K/V post-gate RMSNorm weights cannot be mapped to their streams;
* a checkpoint load would silently reorder or transpose a tensor.
