# WU-11 research: batched continuous serving — implementation challenges

Date: 2026-12-16. Status: research only; WU-11 remains gated on explicit
approval (see `docs/IMPLEMENTATION_PLAN.md`). Full traces/measurements
referenced here: `results/profile/FINDINGS.md`, `results/realistic-workload/`,
`results/long-context/`.

## TL;DR

Continuous batching is feasible on this codebase because most compute
kernels are already token-batched, but it is **not** a small change: the
single-sequence assumptions are baked into state ownership (one conv
buffer set, one KV set, one scalar position), the batched adapter's
count>1 path (built for prefill chunks of one sequence), and CUDA-graph
capture (fixed shapes). The honest estimate is XL: roughly 3–6k lines
touched/added plus a new equivalence-test surface. A cheaper intermediate
(static slots, no paging) captures most of the shallow-depth gain for
~40% of the effort. Expected prize: ~2–4× aggregate decode throughput at
batch 8/shallow depth, degrading toward ~1.3× at long depths (KV reads
scale with batch); single-stream latency unchanged or slightly worse.

## Where we are today (concrete blockers)

All state lives in `StaticDecodeAdapter`
(`reference/static_decode_adapter.py`) as **single-sequence** objects:

- KV: `_keys_full/_values_full [n_full, kv_heads, max_len, dim]`,
  `_keys_slide/_values_slide [n_slide, kv_heads, slide_len, dim]` +
  `_key_pos_slide` — one sequence's worth, indexed by absolute position.
- Conv: `_conv_buf [num_slots, kinds, taps-1, hidden]` — one history per
  visit, shared by every token the schedule processes. Correct for one
  sequence's time axis; wrong for B sequences interleaved on that axis.
- Position: scalar `_pos_buf [1]` + host `_position_counter`;
  batched prefill fills `_pos_chunk_buf` with one contiguous range.
- Serving: `Engine.lock` serializes everything; `generate()` owns the
  whole adapter→decoder→sampling loop for one request.

The batched adapter's count>1 paths (`_attention_batched_static`,
`_moe_batched_static`) implement **prefill chunks**: tokens are one
sequence at contiguous positions, attended causally as a block
(`prefill_attention`). A decode batch is semantically different: B
independent sequences, each contributing one token at its own position,
attending only to its own KV. Reusing the prefill path would be a
correctness bug (cross-sequence attention), so a new batched-decode
assembly is required even though individual kernels look reusable:

- `decode_attention` already takes per-token `query_positions` and a
  token axis — but KV addressing is `[kv_heads, S, D]` shared storage.
  Batched decode needs per-token KV base offsets (per-seq regions) or a
  block table. The kernel change is small (one more indirection on the
  seq axis); the layout decision is the real work (below).
- MoE grouped GEMM is token-agnostic (rows = tokens × slots) and
  capturable — batching mostly just adds rows. Router/topk are per-row
  ops. This part transfers almost free.
- Short conv: `kernels/short_conv.py` reads history rows indexed by
  (slot, kind) from one buffer. Per-sequence histories need a seq axis
  in the buffer and in the kernel's hist indexing.
- Executor state bank: `run_full_schedule(v0 [count, hidden])` is
  already token-batched; visits carry per-token tensors. A decode batch
  maps naturally onto count=B **if** attention/conv/KV respect per-seq
  state. The loop-carried bank (completed blocks) is per-token-row, so
  no change needed there.

## What batching buys on *this* model (roofline)

Per-token bytes that dominate decode (Q8 experts, measured shapes):

- Active expert weights: ~2.7 GB/token at B=1 (48 visits × ~8 experts ×
  ~(gate 5 MB + down 2.6 MB)) — **shared across the batch**: the batch
  reads each active expert's blocks once for all B sequences that route
  to it (union of experts grows sublinearly; at B=8 most of the 128
  experts are touched per layer, but each block is read once per step
  instead of 8 times).
- Head: 0.92 GB bf16 (or 0.49 GB Q8) per step — shared across batch.
- KV reads: full-attention visits read depth × 18.4 KB/token-position
  (Q8: 8 subs × 8 heads × 128 × 1.125 B × 2). This scales **linearly in
  B** and with depth: at depth 8192, batch 8, KV reads ≈ 8 seq × 8 subs
  × 8192 × 1.15 KB(K+V per sub-head…) — order 10 ms/step, comparable to
  the weight stream. At depth 512 it's negligible.
- Small-op/launch overhead (~35% of decode per profile): amortized
  across B in one graph replay.

Shape of the gain: step time ≈ max(weight-stream (shared), KV-stream
(∝B·depth), compute). Aggregate throughput ≈ B / step_time. Shallow:
~3–5× at B=8. Depth 8k+: ~1.5–2×. Depth 100k+: ~1.1× (KV-bound; batching
also multiplies KV footprint). This matches the literature pattern:
throughput scales until a knee (memory-bound plateau), then flattens —
see "Mind the Memory Gap" (arXiv:2503.08311): batch gains plateau once
DRAM-bound, with attention the last kernel to saturate.

## The memory budget problem (our binding constraint)

Preload-all experts pin 26.6 GB (port alloc) of 34.2 GB physical;
desktop/other ~2.7 GB; head + graph pools + activations ~2–3 GB. That
leaves only ~3–5 GB for KV pool + per-seq state — and we measured the
WDDM paging cliff at ~31.5 GB total footprint (WU-8/profile findings).
Consequences:

- Q8 KV is mandatory (18.4 KB/token-position for full slots).
  ~4 GB pool ≈ 220k token-positions across the batch.
- Sliding-ring state is per-sequence fixed cost: 40 sliding visits ×
  8 heads × 1024 ring × 128 × 2 B × 2 (K+V) ≈ **168 MB per sequence**
  before any full-attention KV. At B=16 that's 2.7 GB of rings alone.
- Graph pools replicate per captured bucket (see below).

So batch 8 at 8k average depth (64k positions ≈ 1.2 GB + 1.3 GB rings)
fits; batch 8 at 32k average does not without shrinking the expert
footprint. Options when that bites: cap per-seq context in batched mode,
core-only expert preload (but captured graphs require all-resident
blocks today — the capture-residency coupling is itself a blocker:
`GraphedBatchedPrefill` forces `_q8_layer_capacity = layers` and
warmups load every layer), or accept fewer concurrent sequences.

## KV layout decision: paged vs per-seq regions vs VA reservation

Three established approaches, in increasing implementation cost here:

1. **Per-sequence contiguous regions** (static slots): each slot owns a
   max_len-sized KV allocation (or Q8 equivalent). Simplest; kernels
   need a per-token base offset. Waste: reserved-but-unused capacity
   per slot caps B × max_len. This is what llama.cpp's server does
   (fixed slots). For B≤8 and max_len≤8192 Q8: 8 × (8192×18.4 KB +
   168 MB rings) ≈ 8 × 318 MB ≈ 2.5 GB — fits.
2. **vAttention-style VA reservation** (arXiv:2405.04437): reserve a
   large virtual address range per sequence, commit physical pages on
   demand (cudaMemReserve/cudaMemCommit on WDDM… availability/API
   friction on Windows is a real question), keep non-paged kernels.
   Paper shows parity with PagedAttention decode throughput with far
   less kernel work. Attractive here because our attention kernels are
   already tuned; but WDDM support for reserve/commit from PyTorch is
   doubtful — needs a spike.
3. **PagedAttention proper** (Kwon et al., SOSP'23): block pool +
   block tables; attention kernels gather via table (+20–26% attention
   latency measured in the paper, hidden under memory stalls at decode).
   Most flexible (dynamic growth, sharing, preemption by recompute/
   swap), most kernel surgery: decode *and* prefill attention, KV
   write paths (incl. Q8 quantize-on-write), ring slots (paged rings
   are awkward — rings could stay per-seq contiguous while full slots
   page; mixed design).

Recommendation if WU-11 proceeds: (1) first, (3) only if dynamic
growth/sharing is required; spike (2) early because it could obsolete
(3) for us.

## CUDA graphs × dynamic batch

Decode graphs are captured per (batch bucket × length bucket). Costs
and traps, from our own captures and the literature (LAPS, PolyGraph):

- Capture is expensive: our bucket capture runs 2 warmup schedules +
  capture (~seconds each); a prefill graph capture is reported at
  8–12 s elsewhere. Buckets {1,2,4,8,16} × lengths {512, 4096, 16384,
  200000} = 20 captures at startup — minutes. Mitigate: capture lazily
  per bucket on first use (stalls that request), or limit buckets.
- Padding waste: batch 5 replays the B=8 graph (11% waste at memory-
  bound decode is mostly harmless; compute-bound prefill not).
- Length buckets: decode attention cost grows with depth; capture
  buckets by seq_len as today (`GraphedAssembledDecoder` already does
  length buckets for one sequence). Batched: bucket = (max depth in
  batch) — ragged depths waste KV reads unless kernels take per-seq
  lengths (decode_attention already masks by per-token q_pos ✓, and
  split-KV slices are per (kv_head, split) over the *buffer* length —
  bucket by max depth caps wasted slice work).
- Plan-buffer alternative (PolyGraph, arXiv:2610.23861): one
  max-shape graph, kernels guard tiles by a device-side shape value.
  Our Triton kernels could adopt this (token-axis guards), replacing
  20 captures with 1 — but grouped-GEMM routing metadata is
  data-dependent (already computed in-graph via counting sort ✓), and
  opaque cuBLAS calls (head, projections) can't guard — they'd need
  padding or max-shape execution. Hybrid: plan-guard Triton kernels,
  pad the few library calls.

## Scheduler

New code, no analogue today (single lock + FIFO-by-arrival):

- **Admission**: VRAM budget accounting (pool tokens, rings, graph
  pools); reject/queue when full. Policy choices (FCFS vs shortest-
  first) affect tail latency; start FCFS.
- **Chunked prefill interleaving**: a new sequence's prefill (10 chunks
  of 512) must not stall decoding sequences for ~1 s. Standard answer:
  interleave prefill chunks between decode steps with a token budget
  per step (Sarathi-style). Our prefill is chunk-graph based; mixing
  prefill chunks and decode steps in one graph is impossible (different
  shapes) — alternate replays: 1 prefill chunk + K decode steps, with
  decode graphs bucketed accordingly. TTFT vs decode-latency tradeoff
  is a policy knob.
- **Preemption**: when pool exhausts mid-generation: recompute
  (drop KV, re-prefill on resume — simple, costs TTFT) vs swap to CPU
  (pinned staging, complexity). v1: recompute-only, or hard admission
  caps that make preemption unreachable.
- **Per-sequence sampling**: different configs/seeds/stop strings per
  sequence; batched greedy argmax in-graph or batched sampling kernels
  + one sync crystallizing B tokens per step (still 1 sync/step-batch).
  EOS/stop checks per sequence on host after sync; finished sequences'
  slots freed mid-stream (batch shrinks → next step uses smaller
  bucket or pads).
- **Streaming**: SSE per sequence must emit as tokens land; with sync
  per step-batch that's natural (emit B deltas per step).

## Interactions with existing features

- **Prefix cache (WU-6)**: single-entry today. Batched world wants
  per-slot last-sequence cache (cheap) or a radix tree over shared
  prefixes (SGLang RadixAttention — phase 2; also enables system-prompt
  sharing across sequences, a real TTFT win).
- **Speculative decoding**: verification is a batched chunk forward
  (`_forward_chunk`) assuming one sequence's contiguous positions.
  Batched speculative = per-seq draft rows with ragged positions —
  doable with the same per-seq addressing as decode batching, but
  snapshot/rollback becomes per-sequence (ring+conv clones × B).
  Recommend: launch WU-11 without speculative; add later per-slot.
- **Tensor-token decode (WU-9, rejected)**: moot — batched host loop
  already amortizes syncs; in-graph argmax per row still useful later.
- **Q8 KV (WU-8)**: required for batching memory; paged Q8 complicates
  quantize-on-write (already kernelized ✓).

## Correctness / validation burden

- Batched decode is a *new numerics path* (different kernel configs by
  bucket): greedy outputs will tie-flip vs sequential at near-ties
  (documented class). Validation: per-sequence golden-token agreement
  rates vs sequential server (target ≥99% prefix agreement on a prompt
  suite), margin analysis at flips.
- **Isolation fuzzing** is the critical test class: interleaved
  sequences with adversarial prompts must not bleed KV/conv state
  (conv is the easiest to get wrong: history rows are time-indexed, so
  a seq-indexing bug corrupts silently). Deterministic replay tests:
  same request set, different arrival orders → same per-seq tokens
  (modulo tie flips).
- Long-tail: EOS mid-batch, stop strings, max_len exhaustion per
  sequence (pool-full behavior), client disconnect mid-step.

## Effort sketch (person-time, this codebase)

| Component | Size | Risk |
|---|---|---|
| Per-seq state layout (static slots) + conv/KV addressing | L | medium (silent corruption class) |
| Batched decode step assembly (adapter path + kernels guards) | L | medium |
| Graph bucket management (capture lazily, padding) | M | capture stalls, pool memory |
| Scheduler + admission + chunked-prefill interleave | L | policy tuning, starvation |
| Server rework (per-seq streams, sampling, errors) | M | API compatibility |
| Validation suite (isolation + agreement) | M | tie-flip noise floors |
| (Phase 2) paged KV / radix prefix sharing / preemption | XL | kernel surgery |

Static-slots v1 (no paging, no preemption, B≤8, Q8 KV, bucketed graphs,
FCFS admission with hard caps): plausibly 2–4 weeks of focused work
including validation. Full continuous batching with paging: 6–10+ weeks
and a permanent maintenance surface. These are guesses with wide bars;
the static-slot spike (per-seq addressing behind a flag, B=2 proof)
would firm them up in days.

## Recommendation

If WU-11 is approved: start with the **static-slots spike** (B=2,
per-seq buffers, batched decode step via decode_attention with seq
offsets, no graphs initially — eager batched step to prove semantics),
measure aggregate throughput at B=2/4/8 shallow, then decide between
(a) shipping static batching and (b) investing in paged KV + scheduler.
Do not start with the scheduler: the state layout is the long pole and
everything else hangs off it.
