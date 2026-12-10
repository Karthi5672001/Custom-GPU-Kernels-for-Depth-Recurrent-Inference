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

At **every** layer of block `Bk` the source list is:

```text
[v0, B1, B2, ..., B(k-1), active_Bk]
```

The active block sum is always included, even at the first layer of a block
where it is the zero vector. Parameter-free RMSNorm maps zero safely to
zero (`rsqrt(eps) * 0 = 0`), so the zero source scores 0 — but its `exp(0)`
term still enters the softmax denominator. Omitting it is **not** equivalent:
with real logits `a_0, a_1`, inclusion gives
`alpha_j = e^{a_j} / (e^{a_0} + e^{a_1} + 1)`, omission drops the `+1` and
rescales the mixture.

Source counts are therefore constant per block:

| Block | Sources (every layer) |
|---|---:|
| B1 | 2 |
| B2 | 3 |
| B3 | 4 |
| B4 | 5 |

For the required core checks:

| Layer | Sources |
|---|---:|
| 6 (first B2) | 3 |
| 11 (last B2) | 3 |
| 12 (first B3) | 4 |
| 17 (last B3) | 4 |

Layer 0 reads `[v0, active_B1]` (`S = 2`). After an attention update in the
first layer of a block, the MoE read sees the same count with the active
source now holding the attention output. Every layer 0–23 has
`S ∈ {2,3,4,5}`, matching the kernel specialisation with no exceptions.

Verification note: this repo contains no pre-existing model reference
implementation to inspect for source-list construction (the recurrent-update
files are an unrelated sigmoid kernel). The semantics above follow the
supplied specification equations. They are pinned by regression tests in
`tests/test_active_source_semantics.py` (layer 0, layer 6 pass 1, layer 6
pass 2, layer 12 pass 2, layer 6 pass 2 MoE after update), each checked
against a hand-computed mixture including the zero source.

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
