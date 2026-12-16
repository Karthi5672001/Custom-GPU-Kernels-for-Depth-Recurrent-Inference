# Loop Development Status

Date: 2026-12-09

## Milestone 0 — baseline preservation

* Branch created: `feature/loop-kernel`.
* Working tree before changes: clean (`main...origin/main`, no modifications).
* Existing suite collection: **189 tests collected**.
* Existing suite result (GPU venv, `C:\Users\Karthi\triton-venv`):
  **189 passed in 10.57s**. The same suite is skipped under the CPU-only
  system Python (`torch 2.12.1+cpu`).
* Stable packed-QKV benchmark **re-run** in the GPU venv
  (`Inkling2minikernel_llm/results/milestone0_packed_qkv_benchmark.csv`;
  BF16, warm-up 100, iterations 1000, repeats 9, `--no-compile`):

  | Tokens | Triton total (median ms) | IQR ms | Eager speedup |
  |---:|---:|---:|---:|
  | 1 | 0.1018 | 0.0218 | 3.83× |
  | 4 | 0.0914 | 0.0054 | 4.40× |
  | 16 | 0.0849 | 0.0081 | 4.72× |
  | 32 | 0.0830 | 0.0018 | 5.53× |
  | 64 | 0.0846 | 0.0159 | 4.25× |
  | 128 | 0.0825 | 0.0022 | 4.90× |
  | 256 | 0.0957 | 0.0107 | 3.64× |
  | 512 | 0.0840 | 0.0035 | 4.62× |

* One baseline **benchmark-harness import typo** was fixed to run the
  benchmark (`fused_kernels.*` → `fused_kernel.*` in
  `fused_kernel/benchmarks/benchmark_attention_projection.py`). No validated
  kernel file was modified.

### Environments

GPU venv (`C:\Users\Karthi\triton-venv\Scripts\python.exe`) — authoritative
for all Triton work:

| Item | Value |
|---|---|
| Python | 3.14.6 |
| PyTorch | 2.15.0+cu134 |
| Triton | 3.9.0 |
| CUDA runtime | 13.4 |
| GPU | NVIDIA GeForce RTX 5090 (31.82 GiB) |
| `TRITON_DEFAULT_FP_FUSION` | 1 |

The system Python (`torch 2.12.1+cpu`, Triton 3.8.0, no CUDA) is used only
for CPU logic checks of the pure-PyTorch references.

## Milestone 1 — loop contract

Status: implemented.

* `loop/contract.py`
* `loop/visit_index.py`

Covered:

* all confirmed dimensions;
* physical block mapping;
* zero-based pass validation;
* cache index formulae;
* 48 unique logical visits;
* inverse coordinate mapping;
* execution schedule (prelude, core passes 1–3, coda);
* visible-source counts;
* cross-pass query order Q/K/V/MoE;
* gate parameter shapes without bias;
* Q/K/V and packed widths.

## Milestone 2 — state bank

Status: implemented.

* `loop/state_bank.py`

Covered:

* v0 snapshot;
* completed B1–B4 sums;
* active block accumulation;
* block-boundary append and zeroing;
* pass reset to `[v0, B1, zero active B2]`;
* frozen previous-pass B2/B3;
* no alias between the frozen bank and current-pass tensors;
* source ordering and source counts 3, 3, 4, 4 at layers 6, 11, 12 and 17
  (zero active block included at block starts);
* validation of shapes, dtypes, wrong-block updates and wrong-block reads.

## Milestone 3 — current-depth AttnRes reference

Status: implemented.

* `reference/attnres_read_reference.py`

Implements the required FP32-reduction reference with source-order preservation
and input-dtype outputs.

## Milestone 4 — current-depth AttnRes Triton kernel

Status: implemented and validated on GPU.

* `kernels/attnres_read.py`
* `benchmarks/benchmark_attnres_read.py`

Design: one program per token; the source count is compile-time specialised
(`S ∈ {2,3,4,5}` at every layer; the zero active block at a block's first
layer is included). Sources are streamed in
1024-wide hidden chunks twice — once for sum-of-squares/raw-dot statistics
(score = `inv_rms · (v·q) / √d`, algebraically equal to the reference form),
once for the weighted mix — so normalised sources are never materialised.
Scores/inverse-RMS live in a `[BLOCK_S]` register vector; all reductions and
the softmax are FP32; debug scores/weights are optional.

Measured vs the PyTorch reference (`T ∈ {1,4,17,128}`, `S ∈ {1..5}`):

| Dtype | Mixed max abs err | Scores max abs err | Weights max abs err |
|---|---:|---:|---:|
| FP32 | 1.19e-6 | 7.15e-7 | 2.09e-7 |
| BF16 | 7.81e-3 | 8.34e-7 | 2.09e-7 |

Compiled kernel (BF16, S=5, BLOCK_CHUNK=1024, num_warps=4): **n_spills = 0**,
n_regs = 48 (from Triton `CompiledKernel` metadata; Nsight Compute was not
run). Benchmark (warm-up 100, iterations 1000, repeats 9, median/IQR,
RTX 5090): Triton ≈ 0.019 ms flat across `T ∈ {1..512}`, `S ∈ {2..5}`
(launch/Python-bound; tensors are L2-resident across iterations), eager
reference ≈ 0.175 ms, speedup ≈ **9.0–9.7×** at every shape including the
primary decode sizes. Full table: `results/benchmark_attnres_read.csv`.

## Milestone 5 — cross-pass reader reference

Status: implemented and tested (not yet committed as a separate milestone;
sits on top of the uncommitted active-source correction).

* `reference/cross_pass_read_reference.py`
* `tests/test_cross_pass_read_reference.py` (33 tests)
* `CrossPassStream` enum (Q=0, K=1, V=2, MOE=3) in `loop/contract.py`

The reference normalises B2/B3 once (FP32), computes all eight scores,
per-stream two-element softmaxes, and the four messages. Measured max
errors vs an independently written per-stream plain expression over
`T ∈ {1,4,17,128}`: FP32 messages 1.8e-6, scores 1.1e-6, weights 3.6e-7;
BF16 messages 7.8e-3 (1 ULP at magnitude 1.0; BF16 tolerance rtol/atol
2e-2, scores/weights stay FP32-tight). Covers identical/zero sources,
identical queries, strongly favouring queries, extreme score saturation
(weights exactly [1, 0], finite), positive-rescaling invariance (measured
deviation 1.7e-5 from the epsilon term at scale 0.25), and source-order
swap semantics (columns swap, messages invariant).

## Checkpoint query ordering — verification gate

Status: **CONTRACTUAL, NOT CHECKPOINT-VERIFIED** for stream ordering
(see `docs/checkpoint_mapping.md`). Update 2026-12-10: the Q8_0 GGUF
arrived and was header-inspected — shapes/names/metadata now verified
(per-layer `blk.{6..17}.loop_msg_query [4,2304]`, gate ctrl weights,
full-attention layers 5/11/17/23 anomalies). Stream row order, layer-0
read semantics, and full-layer triple-query semantics remain open
questions for model code; kernels/references are unaffected. `reference/query_mapping.py`
refuses to assume a concatenation order: conversion to `[12, 4, 2304]`
requires an explicit declared `RawQueryLayout` per raw tensor (from future
checkpoint inspection) and validates that the layouts partition
Q/K/V/MOE exactly once. Core-local 0-11 ↔ physical 6-17 mapping and
pass-invariant per-visit query slicing are implemented and tested
(`tests/test_query_mapping.py`, 9 tests, synthetic layouts only). The
Milestone 5 reference and the Milestone 6 kernel use synthetic queries
already in internal `[Q, K, V, MOE]` order and are unaffected.

## Milestone 6 — fused four-way cross-pass Triton reader

Status: implemented and validated on GPU; no separate commit yet (sits on
top of the uncommitted Milestone 5 + query-mapping work).

* `kernels/cross_pass_read.py`
* `tests/test_cross_pass_read.py` (28 tests)
* `benchmarks/benchmark_cross_pass_read.py`,
  `results/benchmark_cross_pass_read.csv`

Design: one program per token. Each source is streamed in 1024-wide chunks
once for FP32 sum-of-squares + four raw query dots (via a `[4, BLOCK]`
dot tile), then stable per-stream two-value softmaxes are formed, then
both sources are streamed again into a `[4, BLOCK]` mix tile. Normalised
B2/B3 are never materialised in production mode; debug mode optionally
returns FP32 scores/weights `[T, 4, 2]`.

Correctness vs the Milestone 5 reference (`T ∈ {1,4,17,128}`, FP32/BF16,
plus all Milestone 5 edge cases): FP32 messages max err 1.1e-6, scores
7.2e-7, weights 2.4e-7; BF16 messages 7.8e-3 (1 ULP). B2/B3 statistics are
checked directly via implied inverse-RMS recovered from kernel scores.

Profiling (Triton `CompiledKernel` metadata, BF16, chunk 1024, warps 8):
**60 registers/thread, 0 spills, 4096 B shared**; theoretical
register-limited occupancy 0.667 assuming 65536 registers / 1536 threads
per SM (not an Nsight measurement).

Benchmarks (RTX 5090, BF16, warm-up 100 / iterations 1000 / repeats 9 for
warm; 256 MiB cache-thrash buffer between calls for cold):

| Mode | Triton | Eager fused | Eager independent ×4 | torch.compile |
|---|---:|---:|---:|---:|
| Warm (median, all T) | ~0.019-0.020 ms | ~0.18-0.19 ms | ~0.62-0.67 ms | ~0.066-0.078 ms |
| Cold (median, all T) | ~0.030-0.034 ms | ~0.21-0.22 ms | ~0.65-0.67 ms | ~0.086-0.093 ms |

Triton speedup vs eager fused: warm 9.1-9.6×, cold 6.6-7.0×. Warm numbers
are launch-bound with L2-resident inputs; cold numbers (L2 thrashed
between calls) are the ones to use for any bandwidth reasoning. Full
table with IQRs: `results/benchmark_cross_pass_read.csv`.

## Milestone 7 — single message-gate reference

Status: implemented and tested (uncommitted, on top of Milestones 5-6).

* `reference/message_gate_reference.py`
* `tests/test_message_gate_reference.py` (24 tests)

Implements the exact single-gate equations (parameter-free RMSNorm of both
inputs, rank-64 bottleneck `P`, `kappa = 1 - tanh(Fz)`,
`gamma = tanh(Gz)`, `mixed = kappa*x + gamma*m`) in FP32, returning all
eight intermediates. No bias parameters exist in the signature; a
zero-weights test proves `mixed == x` exactly. Covers zero current/message,
saturating controllers (κ→0/2, γ→±1), random real-size tensors
(T ∈ {1,4,17,128} × FP32/BF16) against an independent einsum formulation,
and validation. BF16 outputs (x_norm, m_norm, mixed) use 2e-2 tolerance
(1-ULP scale, consistent with prior kernels); FP32 internals stay tight.

## Milestones 8–12 — gate kernels, three-gate path, inverse-RMS, loop QKV

Status: implemented and validated on GPU (uncommitted).

* M8 `kernels/message_gate_down.py`: parameter-free RMSNorms + implicit
  concatenation + `P` in column blocks; no `[T,4608]` materialised.
  `z` output FP32 (bottleneck stays unrounded between kernels). FP32 err
  vs reference 1.4e-6; 52 regs, 0 spills.
* M9 `kernels/message_gate_up_mix.py`: rank-blocked `Fz`/`Gz` with
  `kappa = 1 - tanh(Fz)`, `gamma = tanh(Gz)` epilogue (clamped algebraic
  tanh, exact saturation in FP32); κ/γ not materialised in production.
  FP32 mixed err 1.7e-6, BF16 0.0156; 58 regs, 0 spills.
* M10 `kernels/message_gate.py`: composed single gate; independent
  three-gate path (3× single) and grouped batched path (stream-generic
  down/up kernels). Grouped ≡ independent exactly (same kernels);
  grouped is ~3× faster at T=1 (0.050 vs 0.157 ms) and T=128, but slower
  at T=512 (0.277 vs 0.190 ms) — keep independent as default pending M18.
* M11 `kernels/qkv_stream_inverse_rms.py`: `[T,3]` FP32 stream statistics
  (weights applied at projection time in M12). Err 1.2e-7.
* M12 `kernels/loop_qkv_projection.py`: three stream GEMMs (own kernel,
  baseline-identical results) packed into `[T,5120]` with per-stream
  inv-RMS stride handling (bug found & fixed via sliced-input tests).
  FP32 err vs plain 3.7e-3 is TF32 `tl.dot` accumulation, identical to
  the validated baseline kernel. Packed output verified end-to-end
  through the preserved baseline `packed_qkv_postprocess` (exact match
  vs manual plain postprocess; the baseline's own `reference_qkv`
  helper is broken upstream — `clip_qk` called with one argument — and
  was left untouched).

Benchmarks (warm, BF16, `results/benchmark_message_gate.csv`): gate_down
~0.024-0.028 ms, gate_up_mix ~0.027-0.031 ms, single_gate ~0.047-0.059 ms,
stream_inverse_rms ~0.014-0.016 ms, loop_qkv ~0.087-0.131 ms across
T=1..512 (launch-bound at decode sizes). Cold-cache numbers for this path
are deferred to the Milestone 18 pass.

## Milestones 13–17 — integration, executor, expansion, model gate

* M13 (`tests/test_loop_layer_integration.py`): layer 6 pass 2 attention
  input built end-to-end (AttnRes → cross-pass → Q/K/V gates → stream
  inverse-RMS → loop QKV → packed postprocess) with **all 14
  intermediates compared** against the references, in both reference
  mode (CPU, BF16) and kernel mode (GPU, BF16).
* M14: MoE input after applying a known attention output to the bank;
  regression-guarded against the pre-attention-mix reuse error.
* M15 `loop/loop_executor.py`: full 48-visit schedule over the state
  bank with injected attention/MoE callables, feature flags with
  reference fallbacks, explicit prelude→core-pass-1 bank transition,
  pass resets, and frozen-bank handling. One real executor bug was
  caught by tests (generic prelude bank has no pass_idx) and fixed.
* M16: expansion validated within the executor tests — staged positions
  (layer 6 pass 2 first core-recurrent visit, pass boundaries, coda
  last), hand-computed block sums from stub outputs (B2=28.5, B3=46.5,
  B4=64.5 for the stub arithmetic), frozen previous bank values.
* M17: **BLOCKED for true model-level correctness.** No checkpoint or
  model harness (embedding, attention compute, MoE experts, final norm,
  LM head) exists in this repo, and inventing those equations is
  prohibited. The strongest available substitute is implemented:
  kernel-mode vs reference-mode executor records agree on packed QKV,
  processed Q/K/V and MoE inputs at **all 48 visits**
  (`test_kernel_mode_matches_reference_mode_all_48_visits`). Final
  hidden/logit/greedy-token agreement remains open until weights and
  the model code are available; per the stop conditions, do not claim
  model-level compatibility before that comparison exists.

## Milestones 18–20 — benchmarking, CUDA Graphs, fusion

* M18 `benchmarks/benchmark_loop_executor.py` +
  `results/benchmark_loop_executor.csv`: one-visit kernel-vs-reference
  (0.69-0.71 ms vs 2.57-2.63 ms warm at all T), full 48-visit schedule
  (kernel 26.4 ms @T=1 / 29.4 ms @T=128 vs reference 89.1 / 101.4 ms,
  ~3.4x), **1414 kernel launches per full schedule**, peak VRAM during
  a profiled run 334 MiB @T=1 / 879 MiB @T=128 (records retain all
  visit intermediates; a streaming executor would hold far less).
  Cold-cache (256 MiB thrash): gate_down 0.056-0.062 ms, loop_qkv
  0.132-0.184 ms at T=1/128. Nsight Compute spot profile of the
  cross-pass kernel at T=128: 6.72 us duration, 60 regs/thread,
  DRAM 11.1% and SM 8.7% of peak — latency/launch-bound, consistent
  with the flat warm timings. Tensor Core utilisation not applicable
  (no tl.dot in this kernel).
* M19 `loop/graph_capture.py`: CUDA Graph capture of one gated
  attention-input visit over static buffers. Replay vs eager forward:
  **0.391 -> 0.097 ms at T=1 (4.0x)**, 0.402 -> 0.164 ms at T=128.
  Prefill stays eager. Update: a graph-capturable
  `StaticLoopStateBank` (preallocated in-place buffers, shared `v0`)
  plus `FullScheduleGraph` now capture the **full 48-visit schedule**;
  fresh-`v0` replay matches eager at every visit (stub-attention
  outputs). The executor also gained streaming mode
  (`retain_records=False` + `on_visit` callback) so decode need not
  retain all visit intermediates. Nsight Compute spot profiles
  (T=128): down 33.4 us / 52 regs, up 20.3 us / 56 regs, fused
  82.9 us / 128 regs with 2 spills (0 spills at warps=8/16, but slower
  at T=512; warps=4 kept). All remain latency-bound (SM 9-22% peak).
* M20 `kernels/cross_gate_down_fusion.py`: fused cross-pass + Q/K/V
  gate-down (one kernel, messages never materialised; mixture
  recomputed in the projection pass). Warm A/B vs unfused: T=1 equal
  (0.0477 vs 0.0479 ms), T=4 0.0495 vs 0.0620, T=128 0.0655 vs 0.0793,
  T=512 0.0951 vs 0.1456 (1.53x). Cold: T=1 fused slower (0.101 vs
  0.079 ms), T=128 equal. Analytic traffic (excl. P reads) is higher
  fused (30.7 vs 18.9 MB @T=512) due to mixture recomputation.
  Verdict: retained as an opt-in warm/decode path; unfused composition
  remains the executor default. Gate-up→inverse-RMS fusion was not
  pursued: inverse-RMS needs a whole-row reduction the chunked up
  kernel cannot finish in its epilogue.
* Follow-up measurements: full-schedule graph replay **4.27 ms vs
  30.5 ms eager at T=1 (7.1x)**, 7.08 vs 35.2 ms at T=128 (5.0x).
  Token-count dispatch implemented from measured crossovers: fusion
  `num_warps=8` for T<=256 (0 spills) else 4; `three_gate_qkv`
  `dispatch="auto"` grouped for T<=256 else independent. Cold AttnRes
  (thrash bench): 0.026-0.032 ms, speedup 5.0-6.9x vs eager cold.
  Additional Nsight spot profiles (T=128): AttnRes 7.3 us/48 regs
  (DRAM 23.7%, SM 6.3%, tensor 0%); stream inverse-RMS 8.0 us/28 regs;
  loop-QKV GEMM launch 34.7 us/60 regs with tensor-pipe 8.6% of peak
  (captured launch landed in the autotune window; treat as indicative).
  AttnRes config sweep (chunk 256-2048 x warps 4/8, T=1/128/512): all
  configs within noise (0.0135-0.0168 ms, 0 spills) — current config
  retained, no change warranted. Prefill spot check at T=1024/2048:
  AttnRes/cross/gate/loop-QKV all match references at BF16 1-ULP scale;
  three-gate auto-dispatch (independent path above 256) finite and
  scaling linearly (0.33 ms @1024, 0.67 ms @2048).

## Checkpoint inspection tooling (pre-download prep)

`reference/checkpoint_inspect.py` parses safetensors and GGUF headers
(streaming reads, no weight loading) and lists tensor names/shapes/
dtypes plus cross-pass query candidates:
`python -m reference.checkpoint_inspect <path>`. It is ready for the
Inkling 2 Mini Q8 download in progress; synthetic-file tests only so
far (real-file verification pending arrival). Streaming executor mode
measured: peak VRAM for a full T=128 schedule drops from 879 MiB
(retained records) to 353 MiB (streaming callback). FP16 and
extreme-scaling (1e4 / 1e-4) spot tests pass for AttnRes, cross-pass
and composed gate kernels.

## Real-model alignment (2026-12-10, checkpoint downloaded)

With the Q8_0 GGUF present and authoritative sources fetched
(llama.cpp `inkling2-loop.cpp`, converter packing, splash reference):

* Stream order (q,k,v,ffn) and cache slots verified; query-mapping
  status flipped to VERIFIED for the GGUF layout.
* GGUF loader (`reference/gguf_loader.py`, F32/BF16 + Q8_0 dequant)
  reads the real file: `[12,4,2304]` msg queries and layer-6 gate
  shapes verified by smoke test.
* **Semantics aligned to the real model**: boundary attention reads
  exclude the zero partial (partial = current residual), layer 0 has
  no attention mix, full-attention layers 5/11/17/23 use triple
  queries + stream norms. This supersedes the earlier include-zero
  correction (which followed the plan prose). Bank, contract,
  executor builder and all affected tests updated; cross-pass
  messages and MoE-after-update semantics are unchanged and still
  match (B2/B3 sums equal the real block states by residual algebra).

## Milestone 17 (fp32 oracle) — model port vs splash reference

* `reference/model_reference.py`: FP32 decode port of the full model
  (embedding, 48 applications with AttnRes mixes incl. layer-0 no-read
  and full-layer triple queries, short convs incl. dynamic taps,
  relative bias + sink softmax, output gate, MoE router/SITU experts,
  final mix/norm/softcap logits), driven by `reference/gguf_loader.py`
  (F32/BF16 reads, Q8_0 dequant, outer-slice reads for embedding rows
  and individual experts).
* Oracle check (2026-12-11): splash `inkling2_reference.py` (NumPy,
  fp32 mode) vs this port on the real Q8_0 GGUF, tokens [9707, 1879]:
  **max abs logit diff 3.1e-5 / 1.8e-5, cosine ≈ 1.0, argmax agrees**
  (next token 68014 both). This validates the port equations and the
  GGUF weight layout end-to-end in FP32.
* Real-params executor timing (layer 6 params dequantized/cast BF16):
  one visit 0.73 ms @T=1, 0.77 ms @T=128 — consistent with synthetic
  benchmarks (weights are the same shapes; launch-bound).
* Executor wiring: `ExecutorPortAdapter` runs the port's attention/FFN
  halves as executor callables with per-slot caches; env-gated test
  compares traces + logits vs the monolithic port (pass). BF16 mode
  (`rounding="bf16"`, splash rounding points): vs splash `--rows bf16`
  oracle argmax agrees both tokens, cosine 0.998-0.9996, but max logit
  diff ~1.1-1.6 (mean ~0.2-0.3) — per-application trace comparison
  shows gradual few-ULP divergence growth over 48 applications
  (accumulation-order rounding flips), not a single-point error;
  treat BF16 mode as approximate. FP32 mode remains the exact oracle.
* Batched prefill (`prefill()` + batched application halves) now
  shares caches/positions with decode; env-gated test proves prefill
  logits == decode-loop logits, and executor batched adapter traces/
  logits == prefill. FP32 oracle re-verified after refactor
  (max diff 3.1e-5, unchanged). LM Studio's bundled llama-server is
  an engine-plugin binary (not standalone-runnable; oldest avx2
  build also lacks inkling2_loop), so splash remains the oracle.
* Remaining gaps: BF16 rounding residuals are accumulation order
  (documented above). Engine oracle now available: llama.cpp built
  from source (CPU) in Temp; greedy tokens for prompt [9707, 1879]
  match our port exactly (68014 -> 54081 -> 68014, logprob diffs
  0.0002-0.15 in both rounding modes). Residency: `build_all_layer_params`
  loads all 24 layers' real weights BF16 (executor full-schedule test
  passes). Long-context validation: 2100-token and 8300-token prompts
  (SWA eviction + log-scale paths) match the engine's next token
  (220) with logprob diffs <=3e-4; prefill is internally chunked
  (512 rows) after an OOM at 8300 revealed dense-score memory limits.
  Full-schedule graph with real params: replay 7.66 ms vs 40.5 ms
  eager at T=1 (5.3x), bitwise-identical packed outputs. Q8 GEMV:
  split-K variant implemented (auto splits by T) improves the naive
  kernel ~1.7x but still trails dequantized BF16 matmul through the
  wrapper (0.57x at T=1, 0.11x at T=128) — retained as a validated
  building block, not the default expert path.

## Fusion kernels vs vanilla GPU baselines (Steps 1-4 of perf programme)

`results/benchmark_fusion_kernels.csv` (warm, RTX 5090):

* **Chunk-parallel reads** (`attnres_read_chunked`,
  `cross_pass_read_chunked`): ~2x *slower* eager than the originals
  (extra launch + partials traffic); parity under CUDA Graph
  (0.0079 vs 0.0075 ms attnres @T=1). Originals remain default.
* **Grouped Q8 expert GEMM** (`kernels/q8_grouped_gemm.py`, split-K
  GEMV lineage): beats `torch._grouped_mm` on resident BF16 weights
  incl. host sort overhead — 2.01x @T=1, 1.64x @T=8, 1.61x @T=128.
* **Fused QKV+postprocess** (`kernels/qkv_fused_postprocess.py`): v1
  per-head GEMV won @T=1 (11.4x vs plain unfused) but lost @T=512
  (0.50x). v2 rewrites it as a blocked GEMM with BN=128 aligned to one
  head (weight-tile reuse across 32 tokens, clip/RMS epilogue
  in-register): beats GEMM+baseline postprocess at **every** measured
  T — 3.3x @T=1, 4.4x @T=16, 3.3x @T=128, 1.6x @T=512. Executor
  dispatch is now unconditional in kernel mode; graphed full
  schedule: 3.7 ms @T=1, 6.4 ms @T=128, 15.2 ms @T=512.
* **Decode attention** (`kernels/decode_attention.py`, online softmax
  with sink + relative bias + SWA mask): 9-22x vs eager torch math.
* **Persistent visit kernel: deferred by measurement.** Graphed
  full-schedule replay (7.66 ms/token, real params) already collapses
  launches; a persistent kernel's remaining wins are inter-kernel
  gaps (~1-2 us x ~12 kernels x 48 visits ≈ 0.6-1.2 ms/token, ~10%)
  plus small intermediate traffic at T=1 — not justified against the
  implementation risk now that graphs exist. Revisit only if a
  profile shows gaps dominating.
* Per-token expert IO killed on the decode path: Q8 expert blocks are
  memmap-sliced and cached on-device (byte-budgeted LRU, 4 GiB default
  ≈ 507 experts) and fed to the grouped GEMM; port decode went
  7.7 s/token (per-token disk slice loads) -> 3.8 s (FP32 slice cache)
  -> **1.9 s/token** (Q8 block cache). Remaining decode cost is cache
  misses (new experts per token) + torch-op overhead in the port.
* CUTLASS probe (Temp, not in tree): legacy `cutlass::gemm::device::Gemm`
  BF16 kernel builds/runs correctly on sm_120 via torch extension
  (MSVC + ninja + /Zc:preprocessor) but the default tile is 4-10x
  slower than torch GEMM — competitive CUTLASS needs SM90/Blackwell
  warp-specialized kernels (examples/48_hopper_gemm class), scoped as
  future work. Clean loop-QKV Nsight profile obtained via a
  fixed-config direct launch (bypassing autotune): 35.9 us @T=128,
  60 regs/thread, DRAM 23.3%, tensor-pipe 25.2% of peak.
* Port decode profiled (torch.profiler, core experts preloaded):
  wall 1.86 s/token vs CUDA self-time 289 ms/token -- launch/sync/
  copy-bound, not compute-bound (grouped GEMM 3.6 ms, mm 10 ms per
  2 tokens). Pageable HtoD memcpy was 39% of CUDA time (expert cache
  misses; hit-rate 82%); ~16k kernel launches/token and ~700 stream
  syncs/token (`.tolist()` in the MoE path).
* All-experts residency: `preload_all_experts` pins all 24 layers'
  Q8 blocks (~26 GB; 29.3 GB allocated including cached weights and
  the output head). Decode 1.86 -> 1.20 s/token, expert hit-rate
  100% (384 hits/token, 0 misses). The output head is now also
  cached on device (previously re-sliced from the file every token,
  ~1.8 GB/token of HtoD): decode -> **0.224 s/token** eager.
* BF16 weight paths in the port: in bf16 rounding mode the
  attn_q/k/v/rel/gate/output projections and loop ctrl_down weights
  are BF16-cast and routed through `_proj` (tensor-core matmuls);
  router, forget/gain, norms and clip scales stay FP32. Added
  `expert_cache_stats()` hit/miss instrumentation. Single-token
  MoE with resident layers now gathers blocks by GPU indexing
  (no host syncs).
* CUDA-graph capture of port `decode_token` attempted and blocked
  (probed): (1) embedding lookup is a pageable CPU->GPU copy
  (capture requires pinned memory); (2) the grouped-GEMM wrapper
  is data-dependent at launch (`unique_consecutive` shapes,
  `counts.max().item()`, data-derived grid, `.item()` range
  validation); (3) Python-int position is baked into tau/distance
  computations; (4) KV cache and conv-history grow via `torch.cat`
  (changing shapes). A static-shape decode variant (preallocated
  KV buffers, position tensor, fixed-grid grouped kernel) is the
  prerequisite; scoped as future work. The port remains the
  FP32-exact oracle; the graphed executor path is the performance
  path.
* Static-shape Q8 grouped GEMM for decode
  (`kernels/q8_grouped_gemm_static.py`): fixed grid from shapes only,
  expert id loaded in-kernel, FP32 FMA accumulation, no host syncs
  (CUDA-graph capturable; verified by capture/replay test). At decode
  shapes it beats the sorting grouped wrapper **12.4x** (gate_up
  21 vs 263 us) / 11.6x (down) because wrapper sort/unique/.item()
  overhead dominates at T=1; at T=128 the grouped kernel rightly
  wins (static 0.53x). Port single-token MoE now uses it (resident
  path skips gather copies too): decode 0.224 -> 0.202 s/token.
  Benchmark: results/q8-grouped-static/bench.csv.
* CUTLASS on sm_120 re-probed (benchmarks/bench_cutlass_gemm.py,
  results/cutlass-gemm/bench.csv): CUTLASS 3.x SM120
  warp-specialized collectives only support F8F6F4 MMA -- plain BF16
  instantiation static-asserts ("SM120 TmaWarpSpecialized builder
  currently only supports F8F6F4 MMA"); the FP8 collective compiles
  but kernels fault with misaligned shared-memory accesses
  (compute-sanitizer) in the configurations tried (128x128x128,
  FP32/BF16 epilogues), and FP8 is outside the BF16 scope anyway.
  Legacy device-GEMM BF16 is correct (err <=7e-6) but 0.10-0.25x
  torch at QKV shapes (~0.18 ms fixed host overhead). Conclusion:
  stay with Triton + cuBLAS on this GPU; revisit when SM120 BF16
  builders land upstream. Grouped expert GEMM via CUTLASS not
  pursued (no BF16 path; our Q8 Triton grouped kernel already
  beats torch grouped_mm 1.6-2.0x measured earlier).
* Tiled flash-style prefill attention (`kernels/prefill_attention.py`):
  program per (16-query block, head), KV streamed in blocks, tl.dot
  scores/accumulation, rel-bias gather over distance chunks, sink-seeded
  online softmax, causal+SWA masks, bf16 rounding points matching the
  port. Beats decode_attention 1.07-1.38x @T=128, ~2x @T=512, 2.8-3.0x
  @T=2048 (results/prefill-attention/bench.csv); port uses it for
  chunks >=64 (real-checkpoint prefill==decode-loop and chunking
  invariance tests pass). No window start-block skip (positions are
  absolute, loop indices are array-local).
* Packed-QKV semantics bugfix: unfused branch of build_attention_inputs
  left packed_qkv as the RAW projection while fused mode stores the
  post-processed concatenation (benchmark_loop_executor's
  kernel-vs-reference assert compared raw vs postprocessed -> V-segment
  mismatches; suite tests compare q/k/v and stayed green). Unfused
  branch now also stores the post-processed concat.
* Per-visit launch fusion (persistent-visit, staged form): inverse-RMS
  + weighted norm-apply fused into one kernel
  (`qkv_stream_norm_apply`, also serves MoE single-stream norm),
  replacing the inverse-RMS kernel + ~9 torch ops in
  build_attention_inputs and 3 ops in build_moe_inputs. Full-schedule
  kernel launches 2037 -> 933 @T=1; eager 28.5 -> 23.3 ms; graphed
  replay 3.79 -> 2.87 ms @T=1 (6.51 -> 5.25 ms @T=128). A monolithic
  one-launch-per-visit kernel (incl. the QKV GEMM phase, needing
  grid-wide sync between unlike tilings) was not pursued: remaining
  graph-replay time is dominated by kernel execution (cross+down
  latency, grouped GEMM), not gaps. See Nsight table below.
* Nsight fixed-config profiles (results/nsight-profiles/profiles.csv):
  _q8_grouped_kernel gate_up @T=128: 1.34 ms, DRAM 33%, tensor pipe
  16%, 66 regs (dequant/load-bound); @T=1 the kernel itself is 78 us
  vs 263 us wrapper total (~185 us host sort/unique/sync overhead --
  the static kernel removes it). _fused_cross_gate_down_kernel:
  66-67 us at BOTH T=1 and T=128 (single program per token; pure
  latency, tensor pipe 0%) -- at decode ~1.6 ms/token of the 2.87 ms
  graph replay; splitting its phases/streams across programs is the
  next kernel-level target. Loop-QKV stream projection fixed-config:
  35.9 us @T=128, 60 regs, DRAM 23%, tensor 25%.
* Cross+down split kernel (`fused_cross_gate_down_split`): grid
  (T, 3*rank_blocks); Passes A/B recomputed per program, Pass C
  parallelised over streams x rank slices. Nsight @T=1: 24.1 us vs
  66.1 us unsplit (44 vs 88 regs); event-loop bench (results/
  cross-gate-down-split/bench.csv): 1.44x @T=1 (rb1), 1.14x @T=128
  (rb2), neutral at T>=512. Dispatch guidance: rb1 @T=1, rb2
  1<T<=256, unsplit above. Not yet wired into the executor (which
  uses separate cross+gate stages; adoption is a follow-up).
* Assembled executor decode measured (real params + ExecutorPortAdapter
  + preload_all port, BF16 kernel flags): eager full schedule
  ~150 ms/token (vs 202 ms monolithic port), logits match monolithic
  (argmax 68014, maxdiff 0.18). FullScheduleGraph capture with the
  adapter fails at the port attention core's
  `torch.tensor([position], device=...)` CPU->GPU copy (pinned memory
  required); behind it sit KV-cache cat-growth shapes and Python-int
  position baking. A static-KV adapter (preallocated buffers, position
  tensor) is the prerequisite for graphed assembled decode -- scoped
  as the next increment; estimated assembled-graph time once built is
  ~10-20 ms/token (unmeasured).
* Graphed assembled decode (`reference/static_decode_adapter.py`):
  StaticDecodeAdapter mirrors ExecutorPortAdapter with preallocated KV
  ([48, kv, max_len, dim] fp32, index_copy_ at a position tensor),
  in-place conv-history buffers, and the decode_attention kernel;
  GraphedAssembledDecoder captures the full 48-visit executor schedule
  in one CUDA Graph (embedding slice + final logits stay eager).
  Measured (results/graphed-decode/bench.csv): **25.2 ms/token @
  max_len=256 (39.8 tok/s), 29.9 ms @2048** after fused-gate adoption
  (below); 31.7/37.1 ms before it -- vs eager assembled ~150 ms,
  monolithic port ~202 ms, llama.cpp CPU 111 ms/token.
  Greedy sequences match the monolithic BF16 port; logits diverge at
  bf16-rounding level (kernel exp-rounding vs port probs-rounding,
  maxdiff ~1.0 after several steps, argmax stable). State transfer
  from a prefilled port (load_state_from_port) remaps execution-order
  port slots to logical visit indices (they differ from position 18
  onward: coda owns logical 18-23 but executes last). Length-bucketed
  graphs (shorter SEQ_LEN scans) are the next optimization for long
  contexts. Also fixed ExecutorPortAdapter._position init (was
  hardcoded 0; now syncs from the port, fixing attach-after-prefill).
* Fused cross+gate mixed kernel adopted in the executor gated path
  (`fused_cross_gate_mixed`, Pass D added to the split kernel:
  forget/gain apply + mixture recompute in one launch, no messages
  round-trip). Gate stage vs grouped_three_gate_qkv: **1.73x @T=1**
  (32.7 vs 56.6 us), even @T=128, 1.20x @T=512 (results/
  fused-gate-mixed/bench.csv); totals incl. cross-read 2.41x @T=1.
  Executor uses it for shared-mix gated visits at T<=128 (grouped
  above); cross_pass_read still runs for AttentionInputs.messages /
  MoE stream. Graphed decode improved 31.7 -> 25.2 ms/token.
* Capturable grouped Q8 GEMM (`q8_grouped_expert_gemm_capturable`):
  same math as the grouped wrapper but static-shape launch metadata
  (argsort + one-hot counts + cumsum; grid (E, out_blocks, grid_z)
  with an in-kernel stride loop over token blocks and an early-skip
  branch). No .item()/unique syncs; graph capture + replay with new
  inputs verified by test. Measured 1.11-1.86x the grouped wrapper's
  event time at T=1..2048 (results/q8-grouped-capturable/bench.csv) --
  the early-skip branch is essential (without it, masked token-block
  iterations made it 24-75x slower). Not yet wired into the port's
  batched MoE (still grouped wrapper); prerequisite for graphed
  prefill.
* Native CUDA C++ pilot verdict (benchmarks/cuda_pilot/): the static
  grouped GEMV reimplemented via torch C++ extension (nvcc sm_120a).
  v1 (warp-per-8-rows, scalar loads): correct but 0.21-0.42x Triton.
  v2 (warp-per-row, int4 vectorized loads): parity at T=128
  (gate_up 1.02x, down 0.80x) but 0.26-0.47x at T=1 (decode latency:
  too few programs, serial row loops). Eager launch overhead is a
  wash (wall ~ event time for both). Decision: **stay on Triton** --
  hand CUDA at best matches it on this kernel and loses where it
  matters (decode); remaining kernels are bandwidth/latency-bound or
  GEMM-shaped (cuBLAS/Triton-dot territory; CUTLASS BF16 unavailable
  on sm_120). Revisit only if a future kernel is smem-latency-bound
  in a way Triton cannot express.
* Length-bucketed decode graphs (opt-in): GraphedAssembledDecoder can
  capture one graph per KV-length bucket sharing the same buffers
  (smaller buckets scan less masked KV). Measured neutral at tokens
  260-300 (58.7 vs 58.7 ms/token vs single-4096; attention scan is
  not the dominant cost there -- absolute time also rose vs the
  short-context bench, likely sustained-load clocks). Default is a
  single bucket; bucket-crossing correctness covered by test.
* Performance batch (measured): wide-tile static Q8 GEMV (256-elem
  iterations) 80->31.7 us gate_up / 30->21 us down under rotating
  experts, and now beats the grouped wrapper at T=128 too (1083 vs
  1592 us event-loop); adapter reuses executor fused-QKV q (attn_q_clip
  applied adapter-side; exact when clips inactive, verified 3e-5
  pre-scale); graphed batched prefill (static batched adapter +
  capturable GEMM) 96 tok/s vs 14 eager in-session (both
  throttle-affected; argmax agreement 96.7%); grouped-GEMM dispatch
  BLOCK_TOKENS=64 for T>=256 (sweep 1.7-1.8x @T=512); round-elision at
  adapter projection sites (bit-identical); final logits computed
  inside the decode graph; attention window-skip (in-kernel for
  decode, host SEQ_START for prefill; 3.52x at S=8192 sliding).
  Graphed decode at tokens 260-300: 23.3 ms/token single-4096.
  N-gram speculative decoding (verified batched chunks, snapshot
  rollback): exact vs same-path sequential greedy (test), bench after
  130-token warm history: 42.2s vs 84.8s sequential for 64 tokens
  (2.0x, acceptance 45/48 drafts, 1 rounding flip vs size-1 path);
  absolute rates depressed by sustained-load clocks in-session.
  KV-cache quantization deferred (accuracy/long-context only).
* Graphed prefill follow-ups: capture streams records (last visit
  only retained) so the graph pool fits alongside resident experts;
  batched logits load the output head in BF16 chunks in bf16 mode
  (FP32 path unchanged). Two-process bench (fresh allocator state per
  phase): eager port 14.3 tok/s vs graphed 145 tok/s for 512 tokens
  in-session (both throttle-affected; argmax agreement 95.5%).
  Text demo (scripts/demo_generate.py) runs prompt -> graphed
  prefill -> graphed decode with greedy/sampling/speculative modes.
* BF16 rounding residuals (analysis, no code change): divergence vs
  the monolithic port comes from three rounding-point differences,
  all at bf16-ulp scale: (1) decode_attention kernel rounds exp
  weights (then divides by denom) vs port rounding probs=exp/denom;
  (2) fused gate keeps the mixture in FP32 vs materialized BF16
  messages in the grouped path; (3) GEMM accumulation order (tensor-
  core tiles / split reductions vs cublas GEMV).  Measured effect:
  per-visit diffs <=0.25 (1 ulp at magnitude), logits maxdiff ~0.2
  after 1 token growing to ~1.0 after 4 greedy steps, greedy argmax
  agreement holds on all tested sequences (divergence needs a near-
  tie to flip).  Bit-exact BF16 agreement would require replicating
  the port's exact op order everywhere -- rejected as not worth the
  performance cost; FP32 mode remains the exact oracle (3.1e-5).
* Fused adapter projections: sliding layers compute rel+gate+k+v
  (+q when not reused) in one stacked GEMM; full layers use a
  q-stack GEMM plus batched k/v GEMM (dynamic conv projections stay
  separate FP32).  Single-visit outputs match the port to rounding
  level (identical diffs to pre-fusion); graphed decode 23.3 -> 22.1
  ms/token at tokens 260-300 (thermal variance across runs is large;
  bucketed measured 17.9 ms in the same run).
* Causal-end attention skip + 100k-cap A/B: decode/prefill kernels
  stop scanning past the maximum query position in the block (safe
  for linear and ring buffers), so large max_len caps no longer
  penalize short contexts.  Matched-capacity A/B (both servers
  --max-len 100000, same 19-token prompt, 64 greedy tokens):
  improved 9.8 tok/s (first run) / 6.1 tok/s (second, thermally
  soaked) vs original eager port 0.79-0.80 tok/s in both runs
  (7.7-12.5x end-to-end; results/ab-improved-vs-original/bench.csv).
  At the practical 4096 cap the improved decode bench is ~45 tok/s.
  Original server default cap raised to 100000.
* Realistic-workload bench + repeated-prefill bug fix: same
  4773-token document prompt -> 512 greedy tokens, both engines
  cold (results/realistic-workload/bench.csv).  LM Studio bundled
  llama.cpp run directly (backend cuda12 2.86.1, -ngl 999 -c 8192
  -fa on; vendor CUDA DLLs must be on PATH): prefill 3757 tok/s
  (1.27 s), decode 121.7 tok/s, total 5.52 s.  Improved graphed
  engine (--max-len 8192): prefill 138.5 tok/s (34.5 s, derived
  from 8/512 pair), decode 56.5 tok/s (flat vs short context -
  ring KV), total 43.5 s.  Ratios: total 7.9x, prefill 27x,
  decode 2.2x - prefill is now the dominant gap.  The earlier
  LM Studio GUI/API load measured 1.18 tok/s was a pathological
  partial-offload configuration; the same binary fully offloaded
  measures 106.5 tok/s wall on the short 19->64 protocol
  (114.7 tok/s server eval), so that ratio must not be cited
  (see results/lmstudio-vs-improved/NOTE.md).  Bug found by this
  bench: GraphedBatchedPrefill.prefill checked stale
  adapter.position before reset_sequence(), so repeated long
  prefills failed once cumulative length passed max_len; now
  checks only the fresh sequence length (+ regression test
  test_graphed_prefill_repeated_fresh_sequences).
* Prefill logits-cat fix (supersedes the 138.5 tok/s prefill figure
  above): step-profiling the 4773-token prefill showed chunk
  replays at ~0.32 s/512 tokens but the final torch.cat of
  all-position FP32 logits taking 30.1 s - retained [T, 200058]
  logits (3.8 GB) plus the concatenated copy pushed the allocator
  to 38.9 GB reserved, past physical VRAM into WDDM paging.
  GraphedBatchedPrefill gains last_only mode (skip LM head except
  final position; default unchanged for oracle tests/benchmarks);
  serving callers switched (serve_openai, speculative_decode x2,
  demo_generate).  Same workload re-run: improved prefill
  1609 tok/s (2.97 s), decode 57.7 tok/s, total 11.84 s vs
  llama.cpp 3729/121.2 tok/s, 5.55 s - ratios now ~2.1-2.3x in
  both phases (was 7.9x total).  Output text unchanged.
  Regression test test_graphed_prefill_last_only_matches_full_last_row.
* Batched embedding gather (CPU-resident) + greedy sampling shortcut:
  embedding_row_normed did a GGUF slice + HtoD copy per token
  (512x per prefill chunk, ~0.10 s/chunk measured host time).
  embedding_rows_normed gathers from the loader-cached CPU FP32
  embedding matrix and transfers once per chunk, used by the
  graphed prefill path (monolithic oracle row loop unchanged;
  batched RMS reduction differs by ~1 bf16 ulp).  A GPU-resident
  FP32 copy was tried first and caused WDDM paging thrash
  (chunks 0.13 s -> 13-19 s) because allocated+graph-pool memory
  exceeded 32 GB VRAM next to preload-all experts; CPU-resident
  avoids that entirely (93 GB RAM here).  sample_token greedy
  path skips the _penalized_scores clone when repetition penalty
  is disabled (argmax is dtype-order invariant).  Same workload
  re-run: improved prefill 2196 tok/s (2.17 s), decode 58.4 tok/s,
  total 10.94 s vs llama.cpp 3679/121.4 tok/s, 5.55 s (gaps:
  prefill 1.68x, decode 2.08x, total 1.97x).
* Prefill MoE bundle: grouped-GEMM dispatch sweep at real shapes
  (gate 512x2304->2304, down 4096x1152->2304, E=128) found the
  existing 64/64/kb4/w4 config already best; num_stages=2 +
  grid_z 8->4 gains ~4-7%.  Metadata fusion: counting-sort via two
  atomic Triton passes (count/scatter) replaces argsort+one-hot+
  cumsum (~80 us/call eager).  Fused softcap activation Triton
  kernel (kernels/moe_activation.py, algebraic tanh/sigmoid per
  repo pattern) replaces the ~10-op torch formula; headless
  chunks also skip block_mix.  Controlled segment timing:
  steady 512-token chunk graph replay 107 -> 93 ms (-14%).
  Server bench (now with full-prompt warmup so the 8/512 split
  excludes graph-build one-offs; split remains variance-prone):
  improved total 10.68 s (derived prefill ~1.06 s, decode
  53.2 tok/s) vs llama.cpp 5.49 s (3725/122.7 tok/s).  Decode
  profile (32 steps): GPU-bound 17.1 ms/token spread across all
  kernels (wide Q8 GEMM 12.9%, fused QKV 10.3%, many ~1 us cast/
  elementwise nodes) - no single dominant kernel; further decode
  gains need cast/epilogue node reduction, not one fix.
* Q8_0 full-slot KV behind --kv-q8-full (default off) + params-sourced
  q/k/v stacks: quantize kernel (kernels/kv_q8.py) writes int8+FP32
  scales for the 8 full-attention visits; decode/prefill attention
  kernels dequantize in-kernel (KV_Q8 branch); sliding ring stays
  bf16.  Speculative snapshot/restore branches on storage type.
  Validation: kernel tests 8/8 (scales exact, err <= scale/2;
  attention vs eager on dequantized KV); graphed-prefill env suite
  5/5 (Q8 argmax == mono and == bf16 graphed, decode continuation
  agrees); speculative+static-decode suites 6/6.  Depth check:
  greedy 256/256 token agreement bf16-vs-Q8 after an 8192-token
  prompt.  Fit check: Engine(max_len=200000, kv_q8_full=True)
  allocates 32.81 GB / reserves 33.27 GB (< 34.2 GB physical),
  inits in 25 s, short generate OK (bf16 KV at 200k would need
  ~35.9 GB allocated - overcommit/paging).  Shallow bench with
  Q8 on: total 11.55 s (results/kv-q8/bench.csv) vs bf16 10.68 s -
  within run variance; decode-dominated.  Stack sourcing from
  executor params (qkv_weights transposed views) avoids duplicate
  port-cache q/k/v copies: allocated 29.63 -> 29.39 GB at 8k,
  values identical.  Full state/roadmap: docs/HANDOVER.md.
* Phase 1 (single-stream latency priority): attention bias-extent
  skip in both kernels (uniform branch on block min-distance;
  zero bias past extent 1024) + prefill launch tuned by sweep
  (BLOCK_Q16/S32 kept - larger tiles lose at every depth;
  warps4/stages3 for head_dim<=128: -25% @8k, -27% @65k attention,
  neutral shallow; >128 falls back to w8/s2 for SMEM).  Fixed-
  protocol bench benchmarks/bench_steady.py (results/steady-bench):
  engine prefill512 steady 99 ms, prefill8192 1679 ms, decode
  17.8 ms/token; decode_attention one full visit at seq200k =
  6.2 ms (occupancy-bound, ~132 GB/s effective - split-KV is the
  top long-context item, see HANDOVER addendum).  Speculative:
  snapshot redesign (ring+conv+pos only; full KV entries beyond
  pos are causal-masked until overwritten - no 3.5 GB clones at
  200k), proposer rewritten to bytes-rfind frequency ranking
  (2.8 ms -> 0.05 ms/round at 5k history, same ranking semantics),
  server --speculative-ngram (default off, non-streaming only to
  preserve streaming TTFT; EOS/stop semantics replicated).
  Summarization bench (4773->512): sequential 12.6 s vs mad8
  speculative 8.2 s = 1.54x (bf16 chunk-vs-decoder path divergence
  expected; acceptance is path-dependent, treat as indicative).
  Suites: attention+kv8 24/24, speculative 2/2, graphed prefill
  5/5 (earlier), server smoke non-stream+stream OK.
* Executor dispatch wired from measurements: grouped gates for
  T<=256 (shared-mix layers), fused QKV epilogue only for T<=16
  (at T=128 its execution time loses to GEMM+baseline postprocess
  under graphs: 19.3 vs 7.4 ms full-schedule replay — threshold set
  from that regression). With dispatch, graphed full schedule is
  3.24 ms @T=1. Port expert-slice LRU cache: decode 7.45 -> 3.77
  s/token at cache=512 (64-entry default is memory-conservative and
  showed no gain; hot-expert residency is the remaining lever).

## Tests

Commands:

```text
cd Inkling2minikernel_llm
python -m pytest -q            # GPU venv
```

Result (GPU venv): **524 passed, 22 skipped** (real-file smoke/wiring/
prefill/residency tests skip unless `INKLING_GGUF_PATH` is set; all
pass against the downloaded Q8_0 file). Under the CPU-only system
Python the same run gives 228 passed / 318 skipped (CUDA kernel tests
skip).

The tests also pass when launched from the repository root with:

```text
python -m pytest Inkling2minikernel_llm/tests -q
```

Largest absolute differences against an independent PyTorch expression over
`T ∈ {1, 4, 17, 128}`, `S ∈ {2, 3, 4, 5}`:

| Dtype | Normalised | Scores | Weights | Mixed |
|---|---:|---:|---:|---:|
| FP32 | 0 | 1.76e-6 | 4.17e-7 | 2.50e-6 |
| BF16 | 0 | 2.92e-6 | 5.36e-7 | 7.81e-3 |

BF16 mixed-output tolerance is `2e-2`, justified by BF16 rounding and not by
loosening the reference. The FP32 mixed tolerance is `5e-6` absolute because
the independent expression uses a different reduction order (`einsum` versus
multiply-and-sum).

## Benchmark status

* Milestone 0 stable packed-QKV benchmark: re-run in the GPU venv (see the
  Milestone 0 table above); results saved to
  `Inkling2minikernel_llm/results/milestone0_packed_qkv_benchmark.csv`.
* Milestone 4 AttnRes benchmark: run (see Milestone 4 above); results saved
  to `results/benchmark_attnres_read.csv` in this directory. Caveat: the benchmark
  reuses the same input tensors every iteration, so they stay L2-resident;
  cold-cache/DRAM latency will be higher.

## Known limitations and decisions

1. **Active-source semantics (real-model aligned, supersedes earlier).**
   The partial is the current residual: at a block's first layer the
   attention sources are `[v0, completed blocks ...]` with no zero
   source (layer 6 → 2, 12 → 3); layer 0 has no attention mix;
   full-attention layers (5/11/17/23) use three queries. This matches
   llama.cpp/splash/HF and the GGUF tensor inventory. The earlier
   include-zero decision followed the original plan prose and is
   superseded. Pinned by `tests/test_active_source_semantics.py`;
   documented in `loop_contract.md`.
2. Checkpoint shapes/names/stream order are now verified from the real
   GGUF (see checkpoint gate section); remaining unknowns are the
   model-code details needed for a full forward port (conv/relative/
   sink/gate equations are available in llama.cpp/splash, not yet
   ported here).
3. The state bank stores sums in the input dtype. No FP32 master accumulation
   is performed in the reference.
4. The state bank snapshots at block boundaries. This prioritises alias safety
   over reference-path memory traffic.
5. AttnRes, cross-pass, gate down/up, stream inverse-RMS and loop-QKV
   kernels exist and are wired through the loop executor at the input-
   construction level; no CUDA Graph or fusion experiment (e.g.
   single-sweep variants) has been attempted yet, and true model-level
   integration awaits checkpoint weights (Milestone 17 gate).
   Several kernels read inputs twice (statistics + projection sweeps);
   one-sweep variants must be measured against these baselines first.
   Grouped three-gate path is slower than independent at T=512 in warm
   benchmarks (see Milestones 8-12 section).
6. Nsight Compute profiling (spills/occupancy/memory throughput) has not
   been run; spill status comes from Triton compiled-kernel metadata.

## Next safe action

All kernel milestones through 20 are implemented and committed through
a90896f; the static-bank/full-graph increments on top are uncommitted.
Remaining work is gated on external artifacts: obtain checkpoint weights
+ model harness to close the query-mapping verification gate and
Milestone 17 (logit/greedy agreement). Optional further performance
work (outside the original plan scope): persistent multi-layer kernel,
full-pass graph benchmarking inside the executor benchmark, and
revisiting grouped-vs-independent gate dispatch at decode sizes.

## Takeover plan execution (2026-12-15/16, docs/IMPLEMENTATION_PLAN.md)

Steady-bench baseline at plan start (WU-1 commit): decode 17.82 ms/token,
prefill512 99.2 ms, prefill8192 1678.7 ms, decode attn@200k 6.20 ms bf16 /
6.16 ms Q8.

- **WU-1 audit follow-ups** (`5142221`): constexpr K-mask on grouped GEMM
  kernels, conv trim generalization, executor except narrowing, pytest
  dedupe, run_tests baseline guard, bench double-prefill removal.
- **WU-2 split-KV + GQA-packed decode attention** (`8111d61`): auto-split
  above 16k depth; attn@200k 6.20 -> 1.23 ms bf16, 6.16 -> 0.70 ms Q8.
- **WU-3 KV layout A/B**: negative result (position-major <=1.00x bf16,
  worse Q8); head-major kept, no code change.
- **WU-4 fused short-conv** (`7138588`): decode 17.82 -> 15.47 ms/token,
  prefill8192 1679 -> 1615 ms.
- **WU-5 MoE down epilogue fusion** (`63da1c4`): deterministic epilogue +
  fixed-order reduction (atomic variant rejected: nondeterministic,
  logit drift 5.8). Prefill512 99.2 -> 92.3 ms.
- **WU-6 prefix cache** (`67f1883`): `--prefix-cache` opt-in; resume only
  on full-sequence extension; adapter-level bit-exact vs cold last_only.
- **WU-7 Q8 output head**: rejected by measurement (argmax 64/64 exact
  but q8_gemv 0.89 ms vs bf16 GEMM 0.61 ms at T=1).
- **Profiling pass** (`ca21374`): torch-profiler traces on H:\profiles;
  decode MoE GEMM ~20%, qkv_postprocess 14.5%, head 7.8%, elementwise
  tail ~35%; documented the ~30.2 GB reserved WDDM-paging cliff.
- **Comparison rerun** (`6d5b32b`): llama.cpp direct 5.64 s / 120.6 tok/s
  decode vs improved 12.05 s / 55.0 tok/s (4773->512 protocol).
- **WU-9 tensor-token decode**: rejected by measurement (14.92 ms/token
  both ways; capture-dependent tie flips); reverted in full (`4f778a3`).
- **WU-10 down-GEMM grid swizzle** (`d4ba280`): bit-identical; down
  0.89x@4096rows / 0.63x@32768rows micro; on by default for the down
  (weighted-sum) path only. Steady: decode 15.40 ms/token, prefill512
  91.9 ms, prefill8192 1563 ms.
- **WU-8 long-context validation**: complete -- needle@100k and
  needle@190k PASS (`7391.` retrieved at depth; eager preload-all
  path, Q8 KV, 512-chunks), needle@32k partial retrieval (`739` then
  tie-flip, bf16 chunk-path numerics), fill-to-199900 done paged
  (prefill 50 tok/s, decode@200k eager 325.9 ms/token, alloc
  34.66 GB / reserved 36.94 GB). Key finding: graphed engine at 200k
  reserves 33.2 GB > ~31.5 GB available and WDDM-pages (chunk replay
  ~10 s vs 0.09 s); eager path validates correctness. See
  results/long-context/.
- **WU-11 batched continuous serving**: held pending explicit approval.
