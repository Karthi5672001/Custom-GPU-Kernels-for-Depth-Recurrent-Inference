# Decode optimization plan (4 items from the profile pass)

Date: 2026-12-16. Branch `feature/loop-kernel` @ `93f2720`. Source of
evidence: `results/profile/FINDINGS.md` + traces on `H:\profiles\`
(20261216-022611_decode_trace.json). Steady baseline: decode
**15.40 ms/token**, prefill512 91.9 ms, prefill8192 1563 ms.

## Why these four, and why they hold at depth > 5000

All four are **per-token constant costs**: expert weights, the QKV
postprocess, the adapter's elementwise chain, and the output head are
read/executed once per token no matter how deep the sequence is. At
depth the KV attention stream grows, so the *relative* share of these
items shrinks, but the *absolute* ms/token saved is unchanged. The one
real interaction is DRAM bandwidth contention with KV reads at great
depth, which can mask part of the saving -- hence every acceptance
below includes depth checks at 8k and 32k, not just shallow decode.

Depth testing protocol (all items):

- Engine-level checks at `max_len=16384` (Q8 KV) so the process stays
  off the ~31.5 GB WDDM paging cliff documented in
  `results/profile/FINDINGS.md`; measure decode ms/token at depth
  ~512, ~5000 (realistic 4773-token prompt), ~8192 and ~32768.
- Attention-only numbers from `bench_steady.py` must not regress.
- 200k graphed runs remain paging-bound regardless of this plan; do
  not use them for keep/reject decisions.

## Global protocol (same as every prior WU)

1. Backup the file to `%TEMP%\opencode\backups\<name>.pre-<item>`.
2. `bench_steady.py` before, same session; don't commit the before run.
3. Implement + PyTorch-reference unit tests (never infer equations).
4. `bench_steady.py` after; commit only the after CSV under
   `results/steady-bench/` (or a per-item CSV under `results/`).
5. Env-gated integration suite for the touched path
   (`test_graphed_prefill.py`, `test_serve_openai.py`,
   `test_static_decode_adapter.py`).
6. One commit per item, pushed. Report: `item | before → after |
   depth 8k/32k | suites | commit`.

Execution order: **4 → 2 → 1 → 3**. Items 4 and 2 are single-kernel,
isolated, and quick; item 1 is the structural rewrite; item 3 is a
grind that benefits from the kernels 1 and 2 remove.

---

## Item 4: Tensor-core Q8 output head GEMV

**Goal.** Head GEMV 0.61 ms (bf16) -> <= 0.35 ms at T=1 using the
native Q8_0 head (0.49 GB vs 0.92 GB bf16), saving ~0.3 ms/token and
0.43 GB VRAM.

**Evidence.** `_logits_bf16` runs one bf16 cuBLAS GEMV of
`[1,2304] @ [2304,200058]^T`; 0.61 ms measured = ~1.5 TB/s effective,
latency-bound at M=1. Naive Q8 FMA `q8_gemv` was 0.89 ms (WU-7,
rejected). Roofline for 0.49 GB at 3.3 TB/s is 0.15 ms.

**Design.**
- New kernel in `kernels/q8_gemv.py` (or `kernels/q8_head.py`):
  program = (out-block, K-split). Dequantize a `[BLOCK_OUT, 32]` Q8
  block to bf16, transpose to `[32, BLOCK_OUT]`, and `tl.dot` against
  x padded to `[16, 32]` (M=16 padding wastes compute but the kernel
  is memory-bound; tensor cores remove the FMA latency chain).
- Grid: `200058/BLOCK_OUT * SPLITS` -- plenty of programs (>= 3,000 at
  BLOCK_OUT=128, SPLITS=4). Deterministic fixed-order reduction of
  `[SPLITS, vocab]` partials (same pattern as `_slot_sum_kernel`).
- Source the split Q8 head once at load via `loader.q8_matrix(
  "output.weight")` (already used for experts) and cache on the port;
  keep the bf16 head path for T > 1 (prefill) and as fallback.
- Softcap epilogue stays on the reduced logits (same math as today).

**Files.** `kernels/q8_head.py` (new), `reference/static_decode_adapter.py`
(`_logits_bf16` dispatch at T=1), `tests/test_q8_head.py` (new),
`benchmarks/bench_steady.py` unchanged (engine rows cover it).

**Depth check.** Head is per-token constant: verify identical at 32k
decode. Also verify prefill still takes the bf16 GEMM path.

**Acceptance.**
- Argmax agreement 100% with the bf16 head on >= 20 real prompts
  (32+ tokens each); max |logit diff| recorded.
- T=1 head <= 0.35 ms (event-timed, median of 50).
- Steady decode >= 0.2 ms better.
- VRAM: bf16 head not allocated in Q8 mode (-0.43 GB).

**Risks.** Dequantized values equal today's bf16 head rows exactly
(the bf16 head *is* q8-dequant -> bf16), so only accumulation order
differs -- tie-flips possible but not systematic error. Rollback:
dispatch flag defaulting to bf16.

---

## Item 2: `_fused_qkv_postprocess` at T=1

**Goal.** 69.4 µs/visit -> <= 20 µs/visit at T=1 (3.33 -> ~1 ms/step).

**Evidence.** Profile: 106.6 ms over 32 steps for 48 visits/step.
`_fused_qkv_postprocess_kernel` grid at T=1 is `(1, 32)` -- 32
programs on 170 SMs -- each looping the full K=2304 with
`tl.dot([32,128] x [128,128])` where 31 of 32 M rows are masked: 32
programs x 2304x128 weight tile = 18.9 MB read per call in 69 µs
(~274 GB/s). The dot is doing 1/32 useful work.

**Design.** T=1 specialization in the same fused kernel family (the
protected baseline `kernels/qkv_postprocess.py` stays untouched and
available; packed postprocess remains the final stage):
- Split the K loop across programs: grid `(NUM_VECTORS, SPLITS_K)`
  with SPLITS_K=8 (2304/8 = 288 per slice), FMA accumulation for
  M=1 (`tl.sum` like `q8_gemv`) or dot with M padded to 16 if
  measured faster -- decide by measurement.
- Partial `[SPLITS_K, T, NUM_VECTORS, 128]` reduced in fixed order,
  then the clip/RMS epilogue applied on the merged acc (a small
  second kernel, or an epilogue in the split-0 program after a
  grid-wide barrier is unavailable -- so: separate epilogue kernel).
- Keep the existing kernel path for T > 1.

**Files.** `kernels/qkv_fused_postprocess.py`, `tests/test_qkv_fused_postprocess.py`
(T=1 reference tests), adapter call site unchanged.

**Depth check.** Kernel has no KV dependence; verify at 32k once.

**Acceptance.** T=1 <= 20 µs/visit; output bit-identical (FP32 mode)
or bf16-tolerance vs current; steady decode >= 1.5 ms better;
protected baseline tests untouched and green.

**Risks.** The epilogue split adds a launch; if the split kernel +
epilogue is still > 30 µs, try SPLITS_K=16 or fuse the epilogue into
the reduction kernel (reduction reads all partials, so it can apply
clip/RMS inline). Rollback: flag back to the current kernel.

---

## Item 1: Decode-shaped streaming MoE GEMV (the structural gap)

**Goal.** The two `_q8_static_wide_kernel` calls per visit (gate_up and
down) cost ~4.5 ms/step profiled (~3-4 ms unprofiled). Target
~1.5 ms/step total: save **2-3 ms/token**.

**Evidence.** Current kernel (`kernels/q8_grouped_gemm_static.py`,
wide variant): one program per (slot, out-block of 32); 8 slots x 72
out-blocks = 576 programs for gate, each looping 9 iterations of
`[32, 256]` quant tiles + `[32, 8]` scales + serial dependent FMA.
~3.4 CTAs/SM with a dependent load chain -> DRAM latency not hidden
(measured ~1 TB/s gate, ~0.5 TB/s down vs 3.3 TB/s peak). At T=1
arithmetic intensity is ~1 FLOP/byte: this is a pure streaming
problem, so the fix is memory-level parallelism, not bigger tiles.

**Design (new decode-only kernel; keep the existing for prefill).**
`kernels/q8_moe_stream.py`:
- Grid `(T * S * SPLIT_K, cdiv(out, BLOCK_OUT))` -- e.g. SPLITS=4
  quadruples programs to ~2,300 for the gate call; each program's K
  loop shrinks to 2-3 iterations.
- Within a program, unroll 2-4 independent K-groups with separate
  accumulators (ILP without relying on compiler pipelining);
  `num_stages=4-6` hint; vectorized 16-byte loads (the Q8 layout is
  contiguous in K, so a `[BLOCK_OUT, 256]` tile is 32 x 272 B rows).
- Deterministic split-K reduction: partials `[SPLIT_K, T, S, out]`
  FP32 reduced in fixed order into the existing output layout (no
  atomics -- WU-5 established the nondeterminism problem).
- BLOCK_OUT sweep {16, 32, 64}; SPLIT_K sweep {1, 2, 4, 8};
  keep the best per (gate, down) shape and record the sweep table.
- Dispatch in the adapter: T=1 -> stream kernel; T>1 -> existing
  grouped/static path (unchanged).

**Files.** `kernels/q8_moe_stream.py` (new), `reference/static_decode_adapter.py`
(MoE call site dispatch), `tests/test_q8_moe_stream.py` (new, reference
check vs `_q8_static_wide_kernel`), `benchmarks/bench_q8_moe_stream.py`
(new sweep harness), `results/moe-stream/` CSV.

**Depth check.** Expert weights are per-token; the ring KV is
window-bounded. Measure engine decode at 512 / 5k / 8k / 32k;
require improvement at all four (absolute ms saving should be
constant; flag if it shrinks > 50% at 32k -- that would mean bandwidth
contention masks it, still keep but document).

**Acceptance.**
- Bit-comparable to the current kernel at bf16 tolerance
  (FP32 accumulation order differs; document max diff).
- Steady decode >= 10% better overall.
- No prefill change (`test_graphed_prefill.py` green).
- Sweep CSV committed with the chosen config per shape.

**Risks.** Split-K partial traffic is tiny (KB) vs weight stream (MB).
If ILP alone already saturates bandwidth, SPLIT_K=1 wins -- accept
whichever measures best. Rollback: dispatch flag.

---

## Item 3: Elementwise-tail fusion in the adapters

**Goal.** ~2,000 tiny kernels/step (~5 ms profiled) -> -40% CUDA time
in the tail (**~2 ms/token**).

**Evidence.** Decode trace: 1040 + 1084 + 377 + 259x2 + 245 + ... small
elementwise kernels per step, ~1 µs each. Sources are the adapter's
Python op chains per visit: `_round` cast pairs, residual add + round +
delta, router sigmoid/bias/topk/renorm/gather, rel-bias mul-add,
sigmoid gates, `_proj_r` companion casts.

**Design.**
1. Enumerate from the trace: group kernels by name and call site
   (annotate with `torch.profiler` record shapes; cross-reference the
   adapter code paths per visit).
2. Rank clusters by total µs; expected top:
   - residual + round + delta (moe_fn tail) -> one kernel;
   - router block (sigmoid + bias + top-k(8/128) + renorm + gather)
     -> one kernel (top-k of 8 from 128 is a cheap bitonic in-register;
     this also feeds the MoE epilogue weights);
   - `_round` pairs where the next consumer is bf16 anyway -> emit
     bf16 directly from the producing kernel (extend existing fused
     kernels with a STORE_BF16 constexpr);
   - rel-bias table gather + mul-add (already in the attention kernel
     -- verify no duplicate host-side version remains).
3. Implement each as a small Triton kernel with a PyTorch reference
   test; wire into the decode path only (prefill keeps torch ops).

**Files.** `kernels/adapter_fusions.py` (new or extend
`moe_activation.py`/`message_gate*.py` where the math already lives),
`reference/static_decode_adapter.py`, `tests/test_adapter_fusions.py`.

**Depth check.** All per-token; conv history is window-bounded.
Spot-check at 32k.

**Acceptance.** Steady decode >= 8% better; each fused op
reference-tested; monolithic oracle unchanged; no new syncs introduced
(all fusions must be graph-capturable -- verify with the capture test).

**Risks.** Fusion around top-k must preserve exact tie-breaking
(torch.topk order) -- test with adversarial ties. Rollback per cluster.

---

## Expected aggregate

| Item | Expected save | Confidence |
|---|---|---|
| 4 head | ~0.3 ms | high (roofline clear) |
| 2 qkv postprocess | ~2 ms | high (32 programs -> 256) |
| 1 MoE stream | 2-3 ms | medium (sweep-dependent) |
| 3 elementwise | ~2 ms | medium (grind) |
| **Total** | **~6-7 ms** -> ~8.5-9.5 ms/token (**105-118 tok/s**) | |

That lands at or near llama.cpp's measured 120.6 tok/s decode without
changing numerics class. Prefill is out of scope here (separate gap,
already 2x behind at realistic text).

## Out of scope / do not re-litigate

- Requantizing weights (native Q8_0 already; Q4 needs disk + scope).
- Going back to bf16 head at T=1 (item 4 supersedes).
- Atomics for any reduction (measured nondeterministic, WU-5).
- Persistent megakernel as a first move (launch gaps ~10%; do the
  above first, then re-measure).
- 200k graphed runs for keep/reject (paging-bound on this desktop).
