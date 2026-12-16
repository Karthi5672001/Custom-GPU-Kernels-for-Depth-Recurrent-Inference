# Implementation plan — final report

Date: 2026-12-16. Branch `feature/loop-kernel`. Plan:
`docs/IMPLEMENTATION_PLAN.md` (2026-12-15). Hardware: RTX 5090,
torch 2.15.0+cu134, Triton 3.9.0. All benchmarks GPU-vs-GPU.

## Steady-bench baseline (before → after)

| Metric | Plan start (WU-1) | Final (WU-10) | Delta |
|---|---|---|---|
| Decode steady | 17.82 ms/tok (56.1 tok/s) | **15.40 ms/tok (64.9 tok/s)** | −13.6% |
| Prefill 512 steady | 99.2 ms | **91.9 ms** (~5,570 tok/s) | −7.3% |
| Prefill 8192 steady | 1,678.7 ms | **1,563.2 ms** (~5,240 tok/s) | −6.9% |
| Decode attn @200k bf16 | 6.20 ms | **1.20 ms** | **5.2×** |
| Decode attn @200k Q8 | 6.16 ms | **0.70 ms** | **8.8×** |
| Decode attn @65k | (pre-split ~2.2 ms) | 0.65 ms bf16 / 0.55 ms Q8 | ~3.5× |

## Work units

| WU | Title | Status | Commit(s) | Measured delta |
|---|---|---|---|---|
| 1 | Audit follow-ups | ✅ | `5142221` | Latent fixes; no numeric change (542 passed) |
| 2 | Split-KV + GQA-packed decode attn | ✅ | `8111d61` | attn@200k 5.0× bf16 / 8.8× Q8; shallow neutral |
| 3 | KV layout A/B | ✅ negative | — (docs) | Position-major ≤1.00×; kept head-major |
| 4 | Fused short-conv kernel | ✅ | `7138588` | Decode 17.82→15.47 ms/tok; prefill8192 −4% |
| 5 | MoE down epilogue fusion | ✅ | `63da1c4` | Down+reduce 1.20×@512 / 1.69×@4096 rows; prefill512 −7% |
| 6 | Prefix caching | ✅ | `67f1883` | TTFT: +16-token extension 306 ms vs 3.89 s cold (620 tok) |
| 7 | Q8 output head | ❌ rejected | `00f96b9` (docs) | Argmax 64/64 exact, but q8_gemv 0.89 ms vs 0.61 ms bf16 |
| 8 | Long-context validation | ✅ | (this commit) | Needle@100k+@190k PASS (`7391.` retrieved); @32k partial (tie-flip after `739`); fill@200k done paged (prefill 50 tok/s, decode 325.9 ms/tok eager); paging cliff characterized |
| 9 | Tensor-token decode | ❌ rejected | `4f778a3` (docs) | 14.92 ms/tok both ways (Δ0); tie flips; reverted |
| 10 | Down-GEMM grid swizzle | ✅ | `d4ba280` | Bit-identical; down 0.89×@4096rows, 0.63×@32768rows |
| 11 | Batched continuous serving | ⏸ held | — | Research: `docs/WU11_RESEARCH.md`; needs explicit approval |

Supporting work: full profile pass (`ca21374`, traces on `H:\profiles\`,
findings in `results/profile/FINDINGS.md`); GPU-vs-GPU comparison rerun
(`6d5b32b`).

## Versus LM Studio (llama.cpp direct binary, identical protocol)

4,773-token prompt → 512 greedy tokens (`results/realistic-workload/`):

| | llama.cpp | This engine | Ratio |
|---|---|---|---|
| End-to-end | 5.64 s | 12.05 s | 2.1× behind |
| Prefill | 3,473 tok/s | 1,738 tok/s | 2.0× behind |
| Decode | 120.6 tok/s | 55.0 tok/s | 2.2× behind |

Profile attribution for the decode gap (torch profiler, see
`results/profile/`): MoE static-wide GEMM ~20% of step, fused QKV
postprocess 14.5% (69 µs/visit at T=1), head GEMV 7.8%, projections
~10%, attention ~5%, and a long tail of ~2,000 tiny elementwise
kernels/step. No single dominant kernel — the gap is aggregate
small-kernel + MoE-shape inefficiency at T=1, not one hotspot.

Versus the original vanilla eager GPU port (pre-takeover): decode
~5 tok/s (0.202 s/token) → 64.9 tok/s (**~13×**); prefill 61 tok/s
cold → ~5,570 tok/s steady (**~90×**).

## Key findings worth remembering

1. **WDDM paging cliff**: engine at max_len=8192 reserves ~30.2 GB;
   physical 34.2 GB minus ~2.7 GB desktop leaves ~31.5 GB. Any extra
   growth (200k KV buffers, extra graph pools, retained records)
   tips expert weights into system-RAM paging: grouped GEMM collapses
   ~100× at 100% GPU util / ~130 W. This explains several transient
   slowdowns (server startup contention, long-context prefill).
   llama.cpp's leaner footprint avoids it at 200k.
2. **Atomic epilogue reduction is nondeterministic** (WU-5): logit
   drift up to 5.8 run-to-run. Deterministic fixed-order reduction
   kept instead.
3. **Host overhead is already overlapped** (WU-9): removing per-token
   syncs via in-graph argmax changed decode time by 0.0%.
4. **bf16 chunk-vs-decode path divergence** is pervasive at near-tie
   logits (0.056 margin flipped an entire continuation). Exact
   token identity across different execution paths is not achievable
   in bf16 mode; same-path determinism is.
5. **Launch method matters for benchmarks**: servers started via
   PowerShell `Start-Process` from the agent shell ran ~20× slower on
   prefill (job-object throttling). Launch bench servers in the
   foreground shell.

## Tests

- No-env suite: **570 passed / 27 skipped** (env-gated real-checkpoint
  suites pass separately: graphed prefill 6, serve 2, tensor-token
  removed with WU-9 revert).
- Every custom kernel landed with a PyTorch-reference test (split-KV 11,
  short-conv 9, epilogue 8, swizzle bit-exact 1, prefix-cache suites).

## Remaining / deferred

- **200k graphed-engine usability**: validation used the eager path
  because the graphed engine (preload-all + graph pools) reserves
  33.2 GB > ~31.5 GB available and WDDM-pages (chunk replay ~10 s vs
  0.09 s). Usable 200k graphed serving needs a footprint reduction
  (e.g. smaller graph pools, Q8 head) or TCC driver mode on this
  desktop. Eager path at 200k: alloc 34.66 GB / reserved 36.94 GB
  (overcommit), prefill 50 tok/s paged, decode 325.9 ms/token.
- **WU-11**: held pending explicit approval. Research in
  `docs/WU11_RESEARCH.md` (static-slots spike recommended first).
- **Profile-directed follow-ups** (not in plan): `_fused_qkv_postprocess`
  at T=1 (69 µs/visit), elementwise-tail fusion in adapters, tensor-core
  Q8 head GEMV (~0.36 ms/token potential), decode-shaped streaming MoE
  GEMV (the structural gap to llama.cpp at T=1).
