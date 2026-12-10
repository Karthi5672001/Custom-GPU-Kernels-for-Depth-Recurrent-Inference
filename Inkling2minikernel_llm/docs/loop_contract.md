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

## Current-depth AttnRes source order

At the **first layer** of block `Bk`, the active sum is still zero and is not
a visible source:

```text
[v0, B1, B2, ..., B(k-1)]
```

From the **second layer** of the block onward, after at least one layer has
updated it, the active sum is visible:

```text
[v0, B1, B2, ..., B(k-1), active_Bk]
```

Entrance source counts are therefore:

| Block | First layer | Later layers |
|---|---:|---:|
| B1 | 1 | 2 |
| B2 | 2 | 3 |
| B3 | 3 | 4 |
| B4 | 4 | 5 |

For the required core checks:

| Layer | Entrance sources |
|---|---:|
| 6 (first B2) | 2 |
| 11 (last B2) | 3 |
| 12 (first B3) | 3 |
| 17 (last B3) | 4 |

`state_bank.visible_sources()` also exposes the active source after an
attention update in the same layer (needed for the MoE read). `S = 1` occurs
only at prelude layer 0; it is outside the S ∈ {2,3,4,5} kernel fast path and
must not be silently folded into it.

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
