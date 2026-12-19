# Latency-first optimisation plan (2026-12-19, from Nsight Compute)

Nsight Compute on this engine splits the kernels into three regimes with
different fixes. Numbers are from `ncu --section SpeedOfLight` on the
real decode shapes.

| Kernel | Duration | SM-active | DRAM | Regime |
|---|---:|---:|---:|---|
| `_message_gate_down` | 27.6 us | 2.2% | 8.8% | latency-bound, 4 CTAs |
| `_fused_cross_gate_mixed` | 60.1 us | 1.7% | 6.0% | latency-bound, 3 CTAs |
| `_q4k_static_wide` | 21.1 us | 76% | 66% | bandwidth-bound |

Rules that fall out of this:

- Latency-bound kernels: shorten the **dependent-load chain** or add
  **independent** work in flight. Do NOT merge dependent chains into one
  CTA (measured: fused down+up 67.5 vs 37.0 us; activation into down
  5x slower).
- Bandwidth-bound kernels: fewer bytes or fewer re-reads. Do NOT tune
  tiles/warps (measured flat for dot, warp-per-row, split counts).
- Launch-bound tail: collapse torch chains into one Triton kernel (the
  only fusion class with measured wins).

## Measurement protocol

- Per-kernel: Nsight Compute duration (exact) or CUDA-event median for
  kernels >= 20 us. Sub-20 us event timings are unusable on this box.
- Per-engine: 100k profiled CUDA total is +/-6-12% between identical runs;
  use it only for direction, never for sub-5% claims.
- Correctness: unit test vs the reference + graphed decode oracle.

## Work units

### N1. Gate-down latency (target 27.6 us -> ~10 us)
- Manual double-buffered P loads (prefetch k+1 before reducing k) since
  Triton does not pipeline this non-dot loop; sweep num_stages.
- If insufficient: stats kernel ([rows,2] inv values, one short chain)
  + split-K projection (SPLITS=8) + last-CTA fixed-order reduce, so no
  extra reduce launch. Stats are currently duplicated per split - the
  reason the earlier split attempt lost.
- Gate: ncu duration; 51 gate tests; oracle.

### N2. Cross-gate latency (target 60.1 us -> ~20 us)
- b2/b3 statistics are identical across the 3 stream CTAs: compute once
  (stats kernel or shared via the message read that already normalises).
- Same double-buffer/prefetch treatment; BLOCK_K already 256.
- Gate: ncu duration; 49 tests; oracle.

### N3. Sliding attention (41.6 us x 40 visits = 1.66 ms)
- ncu first: expect the same 2%-duty profile with 8 CTAs.
- Try: BLOCK_S/warps/num_stages sweep; Q8 for the sliding ring (halves
  the KV bytes it reads); if still latency-bound, a CUDA warp-per-head
  kernel (the only measured warp kernel that beat Triton was Q8 down).
- Split-K stays off for sliding (measured 1.0x at best: 52.9 us unsplit
  vs 62-88 split).
- Gate: ncu duration; attention tests; oracle.

### N4. Independent-chain batching in the gate path
- The stats chains of x and m are independent: issue both loads before
  either reduction (already one loop, check the generated order).
- Merge only chains with no data dependency; verify with ncu that the
  extra work overlaps (SM-active cycles do not grow proportionally).

### N5. Torch-chain collapses (the tail, ~2.5 ms)
- Continue the winning class: one Triton kernel per torch chain.
- Current best candidates: the remaining `_round` double-casts, the
  non-grouped `stack(mixed_streams)`, the executor's per-visit selects.
- Gate: strict-removal reasoning + oracle (engine totals cannot resolve
  these).

### N6. MoE L2 / byte tuning (low headroom)
- 66% DRAM with 4.3% L2 hit is near the streaming limit; only byte
  reduction helps and Q4_K already did it. Deprioritised.

## Order and expected outcome

N1 (0.5-1.0 ms) -> N2 (0.3-0.5) -> N3 (0.3-0.5) -> N5 (0.2-0.4).
If N1-N3 land at their targets the 100k decode goes from 11.9 ms
(84 tok/s) to ~10.2 ms (~98 tok/s), i.e. above llama.cpp's 95.3 at 100k.
Each unit keeps only if the ncu duration drops; rollback is one commit.
