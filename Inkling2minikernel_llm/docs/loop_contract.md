# Inkling 2 Mini Loop Contract

This document records the loop semantics encoded in
`loop/contract.py`. The code is the executable authority; this
document is the human-readable mirror.

## Confirmed dimensions

| Quantity | Value |
|---|---:|
| Hidden size `d` | 2304 |
| Gate rank `r` | 64 |
| Query heads | 24 |
| KV heads | 8 |
| Head dimension | 128 |
| Q width | 3072 |
| K width | 1024 |
| V width | 1024 |
| Packed QKV width | 5120 |
| Physical layers | 24 |
| Block size | 6 |
| Core layers | 6–17 |
| Loop passes | 3 |
| Logical visits | 48 |

## Physical blocks

| Block | Physical layers |
|---|---|
| B1 | 0–5 |
| B2 | 6–11 |
| B3 | 12–17 |
| B4 | 18–23 |

## Pass and cache indexing

Pass indices are zero based.

| Execution stage | Coordinates | Cache / visit index |
|---|---|---:|
| Prelude | layers 0–5, pass 0 | 0–5 |
| Core pass 1 | layers 6–17, pass 0 | 6–17 |
| Coda | layers 18–23, pass 0 | 18–23 |
| Core pass 2 | layers 6–17, pass 1 | 24–35 |
| Core pass 3 | layers 6–17, pass 2 | 36–47 |

Formulae:

```text
pass_idx = 0: cache_idx = layer_idx
pass_idx = 1: cache_idx = 24 + (layer_idx - 6)
pass_idx = 2: cache_idx = 36 + (layer_idx - 6)
```

A visit's cache index is identical to its logical visit index. The logical
index is **not** the execution order: the coda executes last but owns visit
indices 18–23.

The 48 visits are unique, and the inverse map is implemented by
`visit_coordinate(index)`.

## Execution schedule

```text
prelude:       layers 0–5,  pass 0
core pass 1:   layers 6–17, pass 0
core pass 2:   layers 6–17, pass 1
core pass 3:   layers 6–17, pass 2
coda:          layers 18–23, pass 0
```

## Current-depth AttnRes source order (real-model semantics)

Aligned 2026-12-10 to the actual model (llama.cpp `inkling2.cpp` mix,
splash `inkling2_reference.py`, gufo FORWARD.md), superseding the earlier
plan-prose interpretation. The partial state is the current residual
stream:

- **Block's first layer (attention read):** the residual is the previous
  block's output, not yet stacked, so sources are
  `[v0, B1, ..., B(k-1)]` — no extra zero source. After the layer's
  attention output, the partial (attention output alone) joins the list
  for the MoE read.
- **Later layers:** `[v0, B1, ..., B(k-1), partial]`.
- **Layer 0:** no attention mix at all (no query tensor in the
  checkpoint); Q/K/V inputs are the normed embedding itself. Its MoE
  read sees `[v0, partial]`.
- **Full-attention layers (5, 11, 17, 23):** three query rows — one
  current mix per Q/K/V stream, all passes.

Entrance counts (attention read):

| Block | First layer | Later layers |
|---|---:|---:|
| B1 | 1 (no mix at layer 0) | 2 |
| B2 | 2 | 3 |
| B3 | 3 | 4 |
| B4 | 4 | 5 |

Required core checks: layer 6 → 2, 11 → 3, 12 → 3, 17 → 4.

Regression tests in `tests/test_active_source_semantics.py` pin these
cases (layer 0 no-read, layer 6 pass 1/2, layer 12 pass 2, MoE after
update, full-layer triple queries) against hand-computed mixtures.

## State transitions

At a block boundary:

1. Append the completed active sum.
2. Zero the active sum.
3. Advance the active block pointer.
4. Never write to the frozen previous-pass bank.

At the start of core passes 2 and 3:

1. Keep `v0` and completed `B1`.
2. Reset current completed B2/B3 and the active B2 sum.
3. Keep previous-pass B2/B3 frozen and read-only.
4. Visible sources are `[v0, B1, active_B2]` where `active_B2` is zero.

At the end of B2:

1. Append current B2.
2. Reset the active sum for B3.

At the end of B3:

1. Append current B3.
2. Snapshot B2/B3 as the next pass's frozen message bank.

## Cross-pass query order

The required order is:

```text
0 = Q
1 = K
2 = V
3 = MOE
```

If checkpoint order differs, convert once during checkpoint loading. Document
the conversion in `checkpoint_mapping.md`.

## Message-gate shapes

No gate uses a bias.

| Gate | P | F | G |
|---|---|---|---|
| One gate | `[64, 4608]` | `[2304, 64]` | `[2304, 64]` |
| Q/K/V/MoE stack | `[4, 64, 4608]` | `[4, 2304, 64]` | `[4, 2304, 64]` |

The down projection consumes an implicit concatenation of the two
normalised 2304-wide vectors and never materialises `[T, 4608]`.
