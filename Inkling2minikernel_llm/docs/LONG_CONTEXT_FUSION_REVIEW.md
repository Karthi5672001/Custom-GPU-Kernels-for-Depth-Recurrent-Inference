# Long-context kernel-fusion review (2026-12-19)

Goal: 5 kernel-fusion ideas that can be argued to guarantee a long-context
decode boost over llama.cpp (LM Studio's backend), for the Inkling 2 Mini
engine on the RTX 5090.

## Method

- Literature search: Flash-Decoding / split-KV, CUTLASS Blackwell decode
  attention, MoE decode fusion (MonoMoE, warp decode, HPC-Ops, AITER,
  mlxcel), KV-append fusion (vLLM `reshape_and_cache`, SGLang
  `fused_qk_rope_reshape_and_cache`, HPC-Ops `HpcRopeNorm`), PDL
  (programmatic dependent launch), exact rounding / FMA chains.
- Own measurements: a 100k-context profile of the engine (below), plus this
  session's accept/reject record for fusion attempts.

## Measured baseline at 100k context (evidence for every idea)

Eager 48-visit decode schedule after a 100k prefill
(`profile_100k_decode.py`, 5 steps, profiled CUDA total 85.2 ms = 17.0
ms/step eager; graph replay is 11.9 ms/token). Per step:

| Kernel | ms/step | Share |
|---|---:|---:|
| `_decode_attn_split_kernel` (full-attention visits, split-KV) | 3.96 | 23.3% |
| `aten::mm` (dense projections) | 1.74 | 10.2% |
| `_decode_attention_kernel` (sliding visits) | 1.66 | 9.8% |
| `_q4k_static_wide_kernel` (MoE gate_up) | 1.35 | 7.9% |
| `_message_gate_down_kernel` | 1.04 | 6.1% |
| nvjet 64x8x128 (projections) | 0.90 | 5.3% |
| `_fused_qkv_postprocess_split_kernel` | 0.85 | 5.0% |
| `aten::copy_` | 0.79 | 4.7% |
| `aten::to` / `_to_copy` | 0.78 | 4.6% |
| `_fused_cross_gate_mixed_kernel` | 0.66 | 3.9% |
| `_q50_static_kernel` (MoE down, Q5_0 layers) | 0.60 | 3.5% |
| `_q8_static_wide_kernel` (MoE down, Q8_0 layers) | 0.41 | 2.4% |
| `aten::cat` + `aten::stack` | 0.83 | 4.9% |
| `aten::mv`/`addmv_`/gemvx | 0.41 | 2.4% |
| `aten::topk` | 0.40 | 2.4% |
| elementwise tail (dozens of entries) | ~2.5 | ~15% |

Attention alone (split + sliding + KV write) is **~5.8 ms = 34%** at 100k,
versus ~8% at depth 520. That is why long-context work must start there.

## The 5 ideas

Each entry: the fusion, the literature evidence, our measured target and
the honest guarantee statement.

### F1. Split-KV attention with a fused (PDL or DSMEM) combine

- Fusion: one kernel for the KV-partitioned attention partials and their
  log-sum-exp merge instead of attention kernel + separate reduce kernel.
- Literature: NVIDIA's CUTLASS Blackwell decode-attention doc lists the
  latency-bound decode path's needs as split-KV plus "optimized
  post-reduction ... (1) PDL so the reduction kernel starts as soon as
  partials are ready, or (2) a single-kernel DSMEM reduction". FlashMLA's
  `combine.cu` launches its combine kernel with PDL over the decode kernel.
  FlashInfer ships PDL-chained metadata -> attention -> split-KV reducer.
- Measured target: `_decode_attn_split_kernel` 3.96 ms/step (495 us/call,
  8 calls). Upper bound = the whole split kernel; realistic = the
  reduce+launch share.
- Guarantee: the merge kernel's launch and the partials round trip
  disappear; work is not serialized (the merge already depends on all
  partials). This is the same class as our 3 winning slices (launch
  removal, unchanged parallelism).
- Risk: the lxe PDL notes record that splitting attention into *more*
  PDL nodes lost 2-8% at batch 1 (each graph node ~1.1 us). We would merge,
  not split, so that failure mode does not apply; but PDL gains at b=1
  were mixed (12/16 within noise).

### F2. KV append fused into the producing attention prologue

- Fusion: write the new K/V straight into the ring/full cache from the
  kernel that produces them (post-conv clip/norm), including the Q8
  quantization and scale store, instead of `index_copy_` + quantize
  kernels.
- Literature: vLLM's `triton_reshape_and_cache_flash` quantizes and writes
  in one kernel; SGLang's `fused_qk_rope_reshape_and_cache` does
  norm+RoPE+cache write; HPC-Ops' `HpcRopeNorm` fuses "QK-Norm + RoPE +
  KV-cache write" and the write-path analysis documents the unfused path
  as three HBM passes over the same key data versus one.
- Measured target: `aten::index_copy_` 0.20 ms + the quantize kernels +
  part of the `copy_`/`to` tail (0.78-0.79 ms each at 100k). The K/V
  writes happen on all 48 visits.
- Guarantee: strictly fewer kernels, same parallelism (the write is
  already one CTA per (slot, head-block)). Exact 1:1 HBM pass removal is
  the documented mechanism.
- Risk: our `_kv_write` is a static index_copy into preallocated buffers;
  the Q8 quantize has its own scale math. Rounding must stay identical
  (the write is a rounding point).

### F3. MoE decode pipeline fusion (router -> gate_up+activation -> down+top-k reduce)

- Fusion: collapse the ~10 per-visit MoE kernels into 2-3 launches:
  gate_up with activation in the epilogue, down with the top-k weighted
  slot reduction and final round in the epilogue.
- Literature (strongest of the five): MonoMoE (FlashInfer) is a
  weight-major persistent megakernel fusing routing, top-k, quantization,
  both projections, activation and reduction in one launch: 1.54x over
  vLLM Triton grouped GEMM and up to 18.7% end-to-end TPOT. Cursor's warp
  decode: gate+up+SiLU one launch (2.84x at batch 1), down+top-k weighted
  sum one launch (1.94x at batch 1). HPC-Ops fused MoE: 1.08-1.21x over
  the best baseline. AITER FP8 MoE: 1.3-1.6x reported. mlxcel fused expert
  decode: +18.8% on a 30B-A3B.
- Measured target: gate_up 1.35 + down 1.01 + activation + router mm +
  slot sum/round ~= 2.8-3.0 ms/step at 100k.
- Guarantee: the literature measures the same fusion at the same shape
  class (batch-1 decode, top-k MoE) as a win in every source; the
  mechanism is removing HBM round trips of the intermediate plus launches.
- Risk: our own naive Triton fusions of activation into down and up into
  down were 5x slower and flat respectively -- the literature's wins come
  from warp-per-row layouts and persistent weight-major grids, not from
  merging tensor tiles. Implement as warp-specialized/warp-per-row, not as
  a naive merge.

### F4. Message-gate chain fusion (cross-read + down + up + mix, all streams)

- Fusion: one kernel per visit for the 4 cross-pass streams: message read,
  rank-64 down projection, forget/gain projections, and the mixture.
- Literature: vertical producer-consumer fusion is the standard pattern
  (PyTorch Inductor pointwise fusion; DNNFusion and Apollo classify such
  chains). In-repo evidence: `fused_cross_gate_mixed` (cross-read + 3
  gates in one launch) measured 1.73x over the grouped gate stage at T=1
  and T=128.
- Measured target: gate down 1.04 + cross gate mixed 0.66 + up mix 0.28 =
  1.98 ms/step at 100k.
- Guarantee: extends an already-measured 1.73x fusion from 3 to 4 streams
  (the 4-stream kernel was written and matches the reference to 0.016
  standalone; it was reverted only because the executor calls it before
  the MOE mix exists -- the fix is to move the MOE stream's mix into the
  attention-input build, which the interface allows as an optional field).
- Risk: the MOE reader mix is read from post-attention sources; the fused
  kernel must be given that mix explicitly (measured this session), else
  it silently computes against the wrong input.

### F5. Per-visit QKV chain fusion: stream norm + projection + post-process (+ rel/gate)

- Fusion: one kernel producing all post-processed attention vectors
  (q, k, v, rel, gate) from the stream inputs: inverse-RMS, Q4_K weight
  stream, learned scales, clips, V-RMS, bf16 rounds.
- Literature: standard vertical fusion; on the same engine the CUDA M1
  kernel (`qkv_m1.cu`) measured 30.7 vs 83.0 us (2.70x) for exactly this
  chain, and our Q4_K weight stream measured 1.6x on the projection alone.
- Measured target: `_fused_qkv_postprocess_split_kernel` 0.85 ms + the
  norm-apply kernel + part of the `mm`/nvjet projections that re-project
  the same vectors (1.74 + 0.90 ms are the dense-projection family).
- Guarantee: strictly fewer launches and the same weight bytes read once
  instead of twice (the adapter currently re-projects k/v/rel/gate that
  the executor already projected).
- Risk: the Q/K/V postprocess is the "final Q/K/V stage" by design rule;
  the adapter's learned-scale clip must move into the epilogue exactly
  (fences), and the conv needs pre-clip k/v.

## Aggregate argument

The five fusions together touch ~9.7 ms of the 17.0 ms eager 100k step
(attention 5.8, MoE ~2.8, message gates 2.0, QKV chain ~1.0 with overlap).
Our default-quality decode at 100k is 84.1 tok/s vs llama.cpp's 95.3
(1.13x). Closing that needs ~1.2 ms off the 11.9 ms graph step; capturing
30-40% of the targeted time does it with margin. Long contexts are where
this pays most: llama.cpp's decode degrades with KV length while ours does
not, so any fixed-cost reduction widens the gap with depth.

## Measured record (updated 2026-12-19, after implementation attempts)

| Attempt | Result |
|---|---|
| Split-KV attention: 4096-key slices instead of 8192 | **Win**: 1.4-1.8x per call at 20k/50k/100k (launch-config, not a fusion) |
| F4a: MOE gate down + up/mix in one kernel | **Rejected**: bit-identical but 67.5 vs 37.0 us (serializes, loses chunk parallelism) |
| Activation fused into the down GEMM input | **Rejected**: 5x slower (81 vs 16.5 us/call) |
| Gate-down tensor-core dot | Flat: 32.1 vs 32.9 us |
| Split-K on the gate-down GEMV | Flat: 43-80 us vs 30.8 baseline |
| CUDA warp-per-row Q4_K GEMV | Slower: 33.5 vs 28.0 us |
| 4-stream fused gate | **Structurally blocked**: MOE gate reads post-attention state |
| W2: KV append + quantize | Already fused in `quantize_kv` |
| Gate-weight stacking per visit | Hoisted to load time (76fc406), speed pending |

Pattern: every fusion that merges a *serial* chain into one CTA loses, and
every byte-reduction trick is flat because the small kernels are
latency-bound. The only class that has won is collapsing a torch
elementwise chain into one Triton kernel (the L2-clip/RMS fusion: 5
kernels -> 1, 0.94 ms/step). Further gains should target that class.

## Honest limits of "guarantee"

- Guaranteed: launch-count reduction and (for F2/F3) HBM round-trip
  removal, with unchanged or increased parallelism.
- Measured elsewhere, not here: F1, F3, F4 speedups on other GPUs and
  engines. F5 has in-repo measurements.
- Our own counter-evidence (table above): most chain merges measured
  1.0x or worse. Each idea therefore has a validation gate (oracle suite
  + profiled CUDA total at 100k) before it is kept.
