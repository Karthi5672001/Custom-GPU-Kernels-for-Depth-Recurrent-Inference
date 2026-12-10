# Checkpoint Mapping

No loop checkpoint has been loaded or converted in Milestones 1–3. This file
records the mapping rules that must be confirmed before integration.

## Cross-pass reader queries

Required logical order:

```text
Q, K, V, MOE
```

If the checkpoint stores these in another order, the loader must reorder them
once and record the source order here. Kernels must not guess or reorder at
runtime.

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
