# Handover — Inkling 2 Mini custom GPU kernels

> **2026-12-18 update:** the Q8_0 checkpoint was deleted and the engine
> now targets the Q4_K_M GGUF. See `docs/Q4_ENGINE_STATUS.md` for the
> current state (Q8_0 paths below remain valid for Q8 checkpoints).

State as of 2026-12-15, branch `feature/loop-kernel` (recent commits:
`279f756` Q8 KV, `e84a3f2` attention bias skip + tuned prefill launch +
steady bench, `36a318a` speculative snapshot/proposer/server wiring;
see `git log`). Working tree clean except the user's untracked
`opencode.jsonc` at repo root (OpenCode provider config — leave it alone).

## Goal

Build and validate custom GPU kernels for Inkling 2 Mini's three-pass looped
core, culminating in a working, performant, text-in/text-out inference path
validated against real checkpoint weights — and measure it honestly against
the stock engine (LM Studio's bundled llama.cpp) on identical workloads.

## The model (key features you must respect)

Thinking Machines Inkling 2 Mini, GGUF `Inkling-2-Mini-Q8_0.gguf` (25.91 GB,
704 tensors) at
`K:\LM Studio\lmstudio-community\Inkling-2-Mini-GGUF\Inkling-2-Mini-Q8_0.gguf`
(plus a vision `mmproj` beside it — vision is **out of scope**).

- **Topology:** 24 physical layers (hidden 2304). Layers **6–17 are looped
  3 passes** → 48 layer visits/token. Logical layer index ≠ execution order
  (see `loop/visit_index.py`); KV/conv state is per **visit slot**, never
  shared across passes.
- **Attention:** 24 heads, 8 KV heads, head_dim 128. Sliding-window (1024) on
  all layers except **5, 11, 17, 23 (full attention)** → 40 sliding visits
  (ring KV) + 8 full visits (linear KV). Relative bias (len 16, extent 1024),
  attention sink logit seeds softmax, QK clip 22.627, per-stream norms.
  Boundary attention reads exclude the zero partial; layer 0 has no attention
  mix; full layers use triple queries + stream norms.
- **AttnRes streams:** cross-pass stream order is **[Q, K, V, MOE]** (verified
  via converter packing `stack(q[2i], kv[2i], kv[2i+1], q[2i+1])`). Passes 2–3
  must **not** use common-input packed QKV (each pass has its own input).
- **MoE:** 128 experts/layer, top-8 routing, expert intermediate 1152,
  softcap activation `tanh(g/c)*c * sigmoid(g) * tanh(u/c)*c`, expert weights
  Q8_0 blocks. ~26.4B params total, ~3.4B active/token (reported).
- **Short convs** on k/v/attn/ffn streams (per-visit state in conv buffers).
- **Vocab** 200,058 (embedding file rows 201,024), native context 1,048,576.
- **Out of scope (deliberate):** vision tower, DSpark/MTP learned drafter,
  NVFP4/MXFP8, training, persistent monolithic megakernel, chat template
  (checkpoint ships none; server chat endpoint concatenates raw
  `role: content`).

## Environment (critical gotchas)

- GPU venv (authoritative): `C:\Users\Karthi\triton-venv\Scripts\python.exe`
  (RTX 5090 32 GB = 34.2 GB decimal; torch 2.15.0+cu134, Triton 3.9.0).
- Real-checkpoint tests are env-gated: set `INKLING_GGUF_PATH` to the GGUF
  above. Always also set `TRITON_CACHE_DIR` and `TORCH_EXTENSIONS_DIR` under
  `K:\LM Studio\lmstudio-community\Inkling-2-Mini-GGUF\.cache\...`.
- **Disk is critically full:** C: ~0 GB free, K: ~2.4 GB free (2026-12-12).
  Do not download anything. Keep temp scripts/logs tiny; outputs go to
  stdout pipes, not trace files. Repo lives on C: — edits are small.
- Run **one engine at a time** (each needs ~26–33 GB VRAM). Ports used for
  tests: 18766–18769. LM Studio's own server uses 1234.
- Temp working scripts from the previous session live in
  `C:\Users\Karthi\AppData\Local\Temp\opencode\` (bench/profile/diag scripts,
  backups in `backups\`). They are **not** in the repo — recreate as needed
  from the descriptions in `docs/loop_development_status.md`.

## How to run

```powershell
cd C:\Users\Karthi\recurrent_depth_gpu_kernels\Inkling2minikernel_llm
# Improved engine (graphed/fused). ~32 GB VRAM at large max-len; Q8 KV
# flag is required for true 200k contexts (see below).
& C:\Users\Karthi\triton-venv\Scripts\python.exe scripts/serve_openai.py --port 1234 --max-len 8192
& C:\Users\Karthi\triton-venv\Scripts\python.exe scripts/serve_openai.py --port 1234 --max-len 200000 --kv-q8-full
# Naive eager reference port (for A/B only; ~0.8 tok/s):
& C:\Users\Karthi\triton-venv\Scripts\python.exe scripts/serve_original.py --port 1235 --max-len 100000
# LM Studio's bundled llama.cpp, standalone (vendor CUDA DLLs must be on PATH):
cd "$env:USERPROFILE\.lmstudio\extensions\backends\llama.cpp-win-x86_64-nvidia-cuda12-avx2-2.86.1"
$env:PATH = "$env:USERPROFILE\.lmstudio\extensions\backends\vendor\win-llama-cuda12-vendor-v2;$env:PATH"
.\llama-server.exe -m "K:\LM Studio\lmstudio-community\Inkling-2-Mini-GGUF\Inkling-2-Mini-Q8_0.gguf" --host 127.0.0.1 --port 1234 -ngl 999 -c 4096 -fa on
```

Tests: `python -m pytest tests/test_graphed_prefill.py -q` etc. (add env vars
above). Kernel-only suites (no GGUF): `test_moe_activation.py`,
`test_q8_grouped_gemm*.py`, `test_kv_q8.py`, `test_sampling.py`.

## What has been done (chronological, this project)

Pre-existing validated baseline (do not regress): contract, 48-visit mapping,
state bank, AttnRes/cross-pass/message-gate kernels, gate down/up, loop QKV
projection with **packed QKV postprocess as final Q/K/V stage** (protected),
stream inverse-RMS, GGUF loader (F32/BF16/Q8_0, memmap experts), FP32 model
port validated vs splash NumPy oracle (max logit diff 3.1e-5), tokenizer
(exact vs `llama-tokenize.exe` 13/13), sampling suite, executor, CUDA-Graph
decode/prefill adapters, OpenAI-compatible server (`scripts/serve_openai.py`),
n-gram speculative decoding (greedy-exact; sampled rejection sampling),
sliding-ring + bf16 KV, causal-end attention skip.

This session's commits:
- `eff5dfa` Causal-end attention skip; original server cap 100000;
  matched-capacity A/B (improved 6.1–9.8 vs eager port 0.79 tok/s).
- `b950296` Realistic-workload bench (4,773-token prompt → 512 tokens) +
  repeated-prefill bug fix (stale `adapter.position` check before
  `reset_sequence()` rejected valid repeats; regression test added).
  Also recorded that an LM Studio GUI/API load measuring 1.18 tok/s was a
  pathological partial-offload configuration — **never cite that ratio**
  (see `results/lmstudio-vs-improved/NOTE.md`). Properly configured direct
  binary: 106.5 tok/s wall short protocol, 114.7 tok/s server eval.
- `a73e12c` Prefill `last_only` mode: skip all-position LM head. The old
  path retained `[T × 200058]` FP32 logits + a concatenated copy (3.8 GB at
  4,773 tokens) pushing the allocator to 38.9 GB → WDDM paging (30.1 s cat).
  Prefill 138 → 1,609 tok/s.
- `62c886e` Batched **CPU-resident** embedding gather (replaces per-token
  GGUF slice+HtoD; a GPU-resident FP32 copy caused paging thrash — do not
  reintroduce) + greedy sampling clone skip. Prefill → 2,196 tok/s.
- `6e044b7` MoE bundle: grouped-GEMM dispatch `num_stages=2, grid_z=4`
  (sweep-verified; block sizes were already optimal), counting-sort routing
  metadata (atomic count/scatter replaces argsort+one-hot), fused softcap
  activation kernel `kernels/moe_activation.py`, headless chunks skip
  block-mix. Steady chunk replay 107 → 93 ms.
- `8bd7a1f` Attention q/k/v stacks sourced from executor params
  (`qkv_weights` transposed views) instead of duplicating individuals in
  the port weight cache. Values identical; allocated −0.24 GB. (rel/gate
  still port-cached — params don't carry them; ~0.34 GB more available.)
- `279f756` **Q8_0 KV for full-attention slots** (`--kv-q8-full`, default
  off): `kernels/kv_q8.py` quantize-on-write (int8 + FP32/block scales),
  KV_Q8 dequant branches in both attention kernels, speculative
  snapshot/restore branches, server flag. Sliding ring stays bf16.

Published figures online (for context, all GPU): stock llama.cpp on 8 GB
cards 15–37 tok/s decode (partial offload, smaller quants, with an upstream
MoE-cache loop bug — llama.cpp issue #32744 — fixed by patches not in
LM Studio's build); fully-resident optimized engines reach 57 tok/s stock /
124 tok/s custom on a 3090 with a 17.6 GB quant. Treat scaled estimates
(e.g. “~151 tok/s on 5090”) as extrapolations, not measurements.

## Current measured performance (RTX 5090, Q8_0 weights, temp 0)

Realistic workload — 4,773-token prompt → 512 tokens, cold (`results/realistic-workload/bench.csv`, bf16 KV):

| Engine | Prefill | Decode | Total |
|---|---:|---:|---:|
| LM Studio llama.cpp direct (`-ngl 999 -c 8192 -fa on`) | 3,729 tok/s | 121.7 tok/s | 5.49 s |
| Ours (graphed/fused) | ~1,609–4,523 tok/s (split derivation is variance-prone) | ~53–58 tok/s | 10.68 s |

With `--kv-q8-full`: total 11.55 s (`results/kv-q8/bench.csv`) — within
variance at shallow depth. Controlled segment timing is the reliable
prefill comparison: steady 512-token chunk replay 93 ms after the MoE bundle.

Decode profile (32 steps): GPU-bound at 17.1 ms/token = wall; no dominant
kernel (wide Q8 GEMM 12.9%, fused QKV 10.3%, hundreds of ~1 µs cast/
elementwise graph nodes). Prefill chunk CUDA is ~56% grouped expert GEMM
(85 TFLOPS gate / 42 TFLOPS down at best — dequant-in-loop design ceiling).

## Validation status

- Baseline suite at session start: 524 passed/22 skipped (GPU, no env).
- New/changed suites all passing at HEAD: `test_moe_activation.py` (7),
  `test_q8_grouped_gemm_capturable.py` + `test_q8_grouped_gemm.py` (20),
  `test_kv_q8.py` (8), `test_graphed_prefill.py` (5, env-gated),
  `test_sampling.py` (8), `test_speculative_decode.py` +
  `test_static_decode_adapter.py` (6, env-gated).
- Q8 KV accuracy: greedy **256/256 token agreement** vs bf16 KV after an
  8,192-token prompt; kernel tests exact scales / err ≤ scale/2.
- Fit at 200k (Q8): Engine init 25 s, allocated 32.81 GB / reserved 33.27 GB
  (< 34.2 GB), short generate OK. bf16 KV at 200k would need ~35.9 GB —
  do not attempt a real 200k bf16 run (paging/OOM).
- Known divergence: bf16 graphed path vs mono/llama.cpp greedy outputs
  diverge at bf16 rounding-path level (documented sources in status doc);
  FP32 mode remains the exact oracle. Argmax agreement is the contract.

## Known issues / gaps

- Server is serial single-sequence (lock), localhost, no auth. Contexts
  beyond `--max-len` error by design. Chat endpoint has no template (raw
  concatenation) — checkpoint ships none.
- Long-context (>8,192) graphed prefill/decode correctness is reviewed by
  construction (causal-end skip, ring positions) but not yet measured at
  32k/200k depth (no needle test at depth yet). Prefill attention and
  decode tok/s at 200k are estimates (~40–45 tok/s decode if KV resident:
  18 KB/token-context Q8 reads vs 32 KB bf16).
- Thermal variance ±10–30% run-to-run: compare same-session back-to-back
  runs only, same prompt/script, GPU-vs-GPU (**never** CPU comparisons).
- LM Studio GUI/API measurements are unreliable unless load settings are
  verified (offload Max, ctx, VRAM residency via `nvidia-smi`). Prefer the
  direct-binary command above for stock-engine numbers.

## Conventions (project rules — keep them)

- One commit per work unit, benchmark CSVs under `results/` included, push.
- Back up any file before editing (previous session used
  `C:\Users\Karthi\AppData\Local\Temp\opencode\backups\`).
- Every custom op checked against an independent PyTorch reference; no
  inferred equations, no silent layout/dtype changes, no shared KV across
  passes, no common-input packed QKV for passes 2–3.
- Protected validated kernels include `inverse_rms.py`, `qkv_projection.py`,
  `qkv_postprocess.py`, `attention_projection.py`; packed QKV postprocess
  must remain the final Q/K/V stage available.
- Outputs (bench/results) belong under `results/`, never repo root.

## Next optimizations (ranked)

1. **Decode node-count reduction.** Profile-guided audit of `_round` cast
   sites and `.float()` conversions in the single-token path
   (`StaticDecodeAdapter._attention_static`, `moe_fn`, executor visits);
   fuse MoE activation + weighted-sum into the decode grouped-GEMV
   epilogues. Target: the ~15% of decode CUDA in tiny elementwise nodes.
   Re-profile with the decode-profile method before/after (steady
   segment timings, not just end-to-end).
2. **Tensor-token decode loop.** Keep the sampled token on GPU (embedding
   gather from a GPU-resident BF16 embedding copy, 0.92 GB — fits at
   shallow max_len; recheck at 200k Q8 where allocated is already
   32.8 GB), sync only every K tokens for EOS/stop checks with rollback
   via the speculative snapshot machinery. Removes per-token host slice +
   argmax sync from the critical path. Greedy fast path first.
3. **Grouped GEMM kernel ceiling.** Current dequant-in-loop Triton kernel
   peaks ~85/42 TFLOPS. A persistent/TMA sm120 kernel is the known big
   lever for prefill (~56% of replay) but is a multi-day, high-risk
   rewrite — prototype standalone against the existing sweep benches and
   only adopt on measured wins at gate/down shapes, T=512/4096.
4. **Long-context validation at depth.** Needle/retrieval correctness and
   decode tok/s at 32k and 200k with Q8 KV; prefill tok/s vs depth curve
   (quadratic full-attention term). gate: if Q8 agreement degrades with
   depth, evaluate q4_0 (1.84 GB at 200k) vs fp8 scales storage.
5. **Remaining dedup:** rel/gate weights into executor params (dataclass
   optional fields) to recover the last ~0.34 GB of duplicated stacks;
   expandable-segment allocator settings in server launchers.
6. **Serving:** concurrency (batched/continuous), TTFT measurement,
   cancellation. DSpark learned drafter only if scope is explicitly
   expanded (needs `mtp.safetensors` ingestion + verify path exists).

## Addendum 2026-12-15 — Phase 1 done; roadmap corrections

Supersedes items 1–3 of “Next optimizations” above where they conflict:

- **Bias-extent skip landed** in both attention kernels (uniform
  branch on block minimum distance; >99% of blocks at 200k skip the
  bias contraction). Attention suites 24/24.
- **Prefill BLOCK_Q increase REJECTED by sweep:** 16/32 is fastest at
  seq 512/8192/65536 (larger tiles lose to register pressure; L2
  absorbs cross-query-block KV reuse). Adopted instead: warps=4,
  stages=3 for head_dim ≤128 (−25% @8k, −27% @65k, neutral shallow);
  >128 keeps w8/s2 (SMEM). Do not re-propose bigger tiles without
  new measurements.
- **Steady baseline** (`benchmarks/bench_steady.py`,
  `results/steady-bench/bench.csv`): prefill512 99 ms, prefill8192
  1679 ms, decode 17.8 ms/token. Attention-only: one full-attention
  **decode visit at seq=200k costs 6.2 ms** (~132 GB/s effective —
  occupancy-bound, 24 programs). ×8 full visits ≈ 50 ms/token at
  200k before MoE/dense time. **Split-KV (Flash-Decoding pattern) +
  GQA packing is now the #1 long-context item**, ahead of the
  grouped-GEMM rewrite (gate GEMM already ~1.42 TB/s ≈ 80% peak;
  down GEMM ~0.75 TB/s has the remaining headroom).
- **Speculative decoding wired into the server** behind
  `--speculative-ngram N` (default 0/off; non-streaming only).
  Snapshot redesigned (ring+conv+position; full KV overwrite-safe
  under causal masking — no multi-GB clones at depth). Proposer
  rewritten with bytes-rfind frequency ranking (same semantics,
  2.8 ms → 0.05 ms/round at 5k history). Summarization bench:
  1.54× at draft=8 (indicative; bf16 chunk-path vs decoder-path
  outputs diverge by tie-flips, acceptance is path-dependent).
- **Literature anchors for remaining work:** Flash-Decoding (Dao
  et al. 2023, split-KV + log-sum-exp combine); FlashAttention-2/3
  GQA in-kernel KV sharing; TritonMoE (arXiv:2605.23911, fused
  gate+up — already single-GEMM here, so its 35% traffic claim
  does not transfer); PyTorch persistent grouped-GEMM (grouped
  launch ordering 1.33× on dense shapes — try grid swizzle on the
  down GEMM before any persistent rewrite); Orca (OSDI’22)
  continuous batching (aggregate gain here is ~2–4× by roofline,
  not 5–8× — expert-union growth at batch 8); RadixAttention
  (SGLang) prefix caching (our cheaper variant: in-place
  single-entry prefix, suffix-only prefill via `_forward_chunk`);
  KIVI (NeurIPS’24) asymmetric KV quant + FP16 residual window —
  only relevant below 8-bit (our Q8 per-32 scales already localize
  K outliers); prompt-lookup decoding (2024) for the n-gram
  proposer’s operating envelope (copy-heavy text, batch=1).

Revised priority order: (1) split-KV/GQA decode attention with
attention-vs-depth bench; (2) fused short-conv kernel (192 `cat`/
chunk → 0); (3) in-place prefix cache; (4) tensor-token decode;
(5) down-GEMM ordering experiment; (6) long-context needle +
fill-to-200k validation; (7) continuous batching only if
multi-stream serving becomes a goal (needs batched state layout).

## Phase-2 addendum (implementation plan WU-2..WU-4)

- **WU-2 split-KV + GQA-packed decode attention** (`8111d61`): new
  `_decode_attn_split_kernel` + combine kernel in
  `kernels/decode_attention.py`; auto-splits above 16k depth
  (pow2, cap 32), `kv_splits=1` keeps the legacy kernel bit-for-bit.
  Decode attention at seq=200k: 6.20 -> 1.23 ms bf16 (5.0x),
  6.16 -> 0.70 ms Q8 (8.8x); 65k: 3.4-3.8x; shallow unchanged.
  11 new tests incl. Q8, auto-vs-legacy, graph capture.
- **WU-3 KV layout A/B: negative result.** Position-major
  [S,H,D] storage through the split path measured 1.00x/0.99x
  (bf16) and 1.15x/1.05x worse (Q8) at 65k/200k depth - below the
  5% keep threshold, so head-major storage stays; no adapter
  change was made.
- **WU-4 fused short-conv** (`kernels/short_conv.py`): compute +
  history-update kernels replace the torch cat/per-lag chain in
  both static adapters (192 cats/chunk -> 0). Steady bench:
  decode 17.82 -> 15.47 ms/token (56.1 -> 64.6 tok/s),
  prefill8192 1678.7 -> 1615.0 ms. 9 new tests; full no-env
  suite 562 passed / 25 skipped; graphed-prefill suite passes.
- **WU-5 MoE down-GEMM epilogue fusion** (`63da1c4`): per-slot BF16
  round + routing-weight multiply in the grouped-GEMM epilogue,
  deterministic fixed-order slot reduction after. An atomic
  in-epilogue reduction was implemented first and REJECTED by
  measurement: run-to-run nondeterminism (max logit drift 5.8)
  broke the Q8-vs-bf16 graphed test and greedy reproducibility.
  Down+reduce micro: 1.20x @T=512, 1.69x @T=4096, maxdiff 0 vs
  two-step. Steady: prefill512 99.2 -> 92.3 ms, decode neutral.
- **WU-6 in-place prefix cache** (`67f1883`, `--prefix-cache`,
  default off): resume only when a prompt extends the full
  resident token sequence (conv state valid only there); suffix
  via existing chunk graphs + single-token tail fallback; cached
  last logits for the empty-suffix case. Adapter-level suffix vs
  cold last_only is bit-exact; vs cold prefill it inherits the
  known bf16 chunk/decode path divergence (tie-flips possible,
  same caveat as speculative). TTFT check: +16-token extension
  306 ms vs 3.89 s cold at 620 tokens.
- **WU-7 Q8 output head: REJECTED by measurement.** The GGUF head
  is natively Q8_0; bf16 head 0.922 GB vs Q8 0.461 GB + 29 MB scales.
  On 64 real final states argmax agreement was 100% (max logit
  diff 0.24 pre-softcap), but `q8_gemv` at T=1 runs 0.89 ms vs the
  bf16 GEMM's 0.61 ms (flat across splits/BLOCK_OUT/warps sweep --
  FMA-dequant bound, no tensor cores), i.e. ~+2% decode time.
  Plan keep-criterion (exact + faster) not met; a tensor-core Q8
  head GEMV (~0.36 ms/token potential) remains possible future
  work but was out of WU-7 scope.
- **Profile (2026-12-16, `ca21374`)**: torch-profiler traces on
  `H:\profiles\` (+ `results/profile/FINDINGS.md`). Decode step:
  MoE static-wide GEMM ~20%, `_fused_qkv_postprocess` 14.5%
  (69 µs/visit at T=1!), head GEMV 7.8%, projections ~10%, and a
  long tail of ~2,000 tiny elementwise kernels/step. Prefill
  chunk: grouped GEMM 52%, attention 7%. Also documented: the
  ~30.2 GB reserved cliff at max_len=8192 -- any extra growth
  tips WDDM into paging (see WU-8).
- **WU-9 tensor-token decode: REJECTED by measurement.**
  Implemented in-graph pinned-host embedding gather (zero VRAM,
  bit-exact vs CPU gather) + in-graph argmax + 8-token sync
  blocks with snapshot rollback; stop-string semantics verified
  exact vs sequential. But: (a) decode speed identical
  (14.92 ms/token both ways over 256 greedy tokens -- host
  overhead was already overlapped with GPU work); (b) greedy
  identity vs sequential breaks at capture-dependent near-ties
  (first flip at a 0.056-logit margin; divergence point varies
  by capture). Code reverted in full; findings recorded here
  and in `results/profile/`.

- **CUDA warp-per-row Q8 GEMV** (`48923d0`, `kernels/q8_gemv_warp.cu` +
  `q8_gemv_cuda.py`): hand-written CUDA with int4 loads and 4
  independent accumulators. Cold down 24.0 us / 941 GB/s vs Triton
  35.4 us / 637; gate par. Opt-in only (`INK2_CUDA_GEMV=1`): per call
  it is exact to one BF16 ulp at the weighted rounding point
  (7e-7 before rounding), but the different reduction order
  amplifies through 48 visits of BF16 rounding points (measured
  greedy agreement 1/128 over 128 tokens, a flip even at an
  8.1-logit oracle margin). Matching Triton's reduction order is
  infeasible, so the oracle-exact decode anchor keeps it off by
  default. With it enabled: decode 11.67 ms/token (85.7 tok/s).
- **QKV postprocess T=1**: swept splits {4,9,18} x warps {4,8} x
  block_k {128,256}: flat 52-57 us (block_k=256 exceeds SMEM);
  best splits=18/warps=8 at 52.2 us kept. The remaining headroom
  needs a wide-GEMM restructure, not tuning.
- **Bit-exact tail fusions: REJECTED by measurement.** Fused
  residual round-delta (4 kernels -> 1) and gate-up round folded
  into the activation kernel were verified bit-identical in
  isolation, oracle and graphed suites passed, but the steady bench
  regressed (decode 15.8 -> 18.4 ms, prefill8192 1.6 -> 2.1 s, one
  run worse still): the added per-call allocations grow the graph
  pools toward the WDDM paging cliff. Reverted; exactness alone is
  not sufficient -- the memory footprint decides.

- **Memory-neutral epilogue fusions: REJECTED by A/B.** Round folded
  into the wide-GEMM store and into the slot-sum store (exactness
  verified bit-identical; all suites passed). Same-environment A/B:
  decode 18.62 ms with vs 17.17 ms at HEAD, prefill mixed -- not
  demonstrably better, so reverted per the keep rule. Note the same
  environment measured HEAD 23% slower than its earlier 13.98 ms
  record with identical code: single-run steady values carry large
  environmental swings; always A/B in one session.
- **Hardware correction**: the RTX 5090's peak DRAM bandwidth is
  ~1.79 TB/s (measured 1,481 GB/s on a device copy = ~83%), not the
  3.3 TB/s quoted earlier in this session. So the decode MoE at
  ~900 GB/s (gate) is ~50% of peak and down at ~500 GB/s is ~28% --
  there is real headroom, but every kernel-level lever tried so far
  (split-K, dot, warps, k-blocks, CUDA warp GEMV) has been measured
  and only the CUDA warp GEMV moved it.

## First commands for the successor
```powershell
git -C C:\Users\Karthi\recurrent_depth_gpu_kernels log --oneline -8
git -C C:\Users\Karthi\recurrent_depth_gpu_kernels status --short --branch
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
# then: read docs/loop_development_status.md (canonical record) and this file;
# run tests/test_kv_q8.py (fast, no GGUF) as a smoke check.
```

- **Quality check of the fast CUDA path (teacher-forced, 82-token text)**: default path mean NLL 2.3455 / ppl 10.44 / top1 44-81; INK2_CUDA_GEMV=1 path mean NLL 19.68 / ppl 3.5e8 / top1 0-81. BF16 rounding points are a chaotic map: one-ulp per-visit differences decorrelate completely within a 48-visit step. The fast path is NOT quality-equivalent and must stay opt-in (evidence for the divergence-policy decision: do not ship as default).
