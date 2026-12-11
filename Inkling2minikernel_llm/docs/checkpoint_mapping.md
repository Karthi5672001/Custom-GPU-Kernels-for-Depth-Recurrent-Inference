# Checkpoint Mapping

> **Cross-pass query mapping status: VERIFIED for the GGUF
> (`inkling2_loop`) layout** (header inspection of the real Q8_0 file,
> 2026-12-10, plus the llama.cpp converter packing
> `stack(q[2i], kv[2i], kv[2i+1], q[2i+1])` = (Q, K, V, FFN)).
> The HF two-tensor split below is conversion history; the GGUF form is
> one `[4, 2304]` tensor per core layer. Loader:
> `reference/gguf_loader.py` (real-file smoke test passes).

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

### Verified from GGUF (2026-12-10, Inkling-2-Mini-Q8_0, 704 tensors)

Header inspection (no tensor data decoded) verifies:

- Architecture `inkling2_loop`; metadata matches the contract exactly:
  embedding 2304, `loop.start=6`, `loop.end=18`, `loop.count=3`,
  `loop.gate_rank=64`, `attn_res.block_size=6`, RMS eps 1e-6,
  `qk_clip=22.6274` (= 16√2, the baseline threshold), heads 24/8 all
  layers, head dim 128, sliding window 1024.
- `sliding_window_pattern` is 0 (full attention) exactly at layers
  **5, 11, 17, 23** and 1 (sliding) elsewhere.
- Cross-pass queries: one tensor per core layer,
  `blk.{6..17}.loop_msg_query.weight`, shape `[4, 2304]`, F32. (The GGUF
  converter merged the reported HF `middle_cycle_cross_pass_*` tensors
  into this per-layer form.) **Row order within the 4 is still
  unverified** — see open questions.
- Gate weights per core layer: `loop_{q,k,v,ffn}_ctrl_down` `[64, 4608]`,
  `loop_*_ctrl_forget/gain` `[2304, 64]`, all F32 — shapes match the
  contract's P/F/G exactly, for Q, K, V and MoE (ffn).
- `attn_res_query`: `[2304]` on most layers, **absent on blk.0**, and
  `[3, 2304]` on blk.5/11/17/23 (the full-attention layers).
  `ffn_res_query`: `[2304]` on every layer including blk.0.
- Separate `attn_{q,k,v}_inp_norm` weights exist **only** on layers
  5, 11, 17, 23 (the full-attention layers); other layers carry a single
  `attn_norm`. This matches the plan note that full-attention layers
  11/17 use distinct Q/K/V norms.
- Globals: `token_embd.weight` `[201024, 2304]` Q8_0,
  `output.weight` `[201024, 2304]` Q8_0, `output_norm.weight`,
  `output_res_query.weight`, `token_embd_norm.weight` (all F32).

### Open semantic questions (do not guess)

1. **Stream row order** in `loop_msg_query` (and the 3 rows of
   full-layer `attn_res_query`): still CONTRACTUAL until converter/model
   code confirms. Our kernels take synthetic `[Q, K, V, MOE]` input, so
   nothing validated so far depends on this.
2. **Layer 0 attention read**: blk.0 has no `attn_res_query` (its
   `ffn_res_query` exists). Whether layer 0 skips the read, uses a zero
   query, or reads with S=1 vs S=2 (zero active) must come from model
   code — it directly affects the layer-0 corner of the active-source
   semantics. Core-loop layers are unaffected (queries present).
3. **Full-attention layers (5/11/17/23)**: three AttnRes queries plus
   separate Q/K/V input norms strongly suggest stream-specific reads
   and norms there, possibly already in pass 1. Our executor currently
   assumes one shared query/norm for pass 1 at every layer; layers
   11/17 in passes 2-3 are gated-stream anyway, but pass-1 (and
   prelude/coda full layers 5/23) semantics need model-code confirmation
   before claiming executor equivalence at those layers.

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
