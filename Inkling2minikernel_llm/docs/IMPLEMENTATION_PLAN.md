# Implementation Plan for the Next Coding Agent

Date: 2026-12-15. Branch `feature/loop-kernel`, HEAD at or after `e4015be`.
Read `docs/HANDOVER.md` and `docs/loop_development_status.md` first; this
plan assumes their context and only adds the execution order.

## Ground rules (non-negotiable, from the project's own history)

- **Backup before editing** any file (previous sessions used
  `C:\Users\Karthi\AppData\Local\Temp\opencode\backups\`).
- **One commit per work unit** (WU), benchmark CSVs committed under
  `results/<topic>/`, then push. Never leave the tree dirty at a WU boundary.
- **Never compare to CPU.** Benchmarks are GPU-vs-GPU only (RTX 5090 here).
- **Judge every change by the steady bench**
  (`benchmarks/bench_steady.py` → `results/steady-bench/bench.csv`) plus the
  server bench; single-run end-to-end numbers carry ±10–30% thermal
  variance. Run before/after in the same session, same prompt, same script.
- **Every custom op needs an independent PyTorch reference check.** Do not
  infer equations; do not silently change layouts or dtypes.
- **Protected validated kernels** (preserve): `inverse_rms.py`,
  `qkv_projection.py`, `qkv_postprocess.py`, `attention_projection.py`;
  packed QKV postprocess must remain the final Q/K/V stage available.
  No shared KV cache across loop passes (semantic rule).
- **VRAM is the binding constraint.** One engine at a time. Do not add
  GPU-resident caches without checking headroom (a 1.84 GB embedding copy
  once caused WDDM paging: chunks 0.13 s → 13–19 s). Prefer CPU-resident
  or streaming.
- **Disk is nearly full** (C: ~0 GB, K: ~2.4 GB at last check): no model
  downloads, no large trace files. Print profile tables to stdout.
- Env for every run:
  `INKLING_GGUF_PATH=K:\LM Studio\lmstudio-community\Inkling-2-Mini-GGUF\Inkling-2-Mini-Q8_0.gguf`,
  `TRITON_CACHE_DIR` / `TORCH_EXTENSIONS_DIR` under
  `K:\LM Studio\lmstudio-community\Inkling-2-Mini-GGUF\.cache\`.
  GPU venv: `C:\Users\Karthi\triton-venv\Scripts\python.exe`.

## Measurement protocol

1. Fast smoke: `pytest tests/test_kv_q8.py tests/test_moe_activation.py tests/test_visit_index.py -q`
2. Steady bench before the change; save the CSV
   (`python benchmarks/bench_steady.py`), don't commit that run.
3. Implement + unit tests.
4. Steady bench after; commit only the after CSV (or both rows).
5. Env-gated integration suites for touched paths.
6. Report: `WU id | bench before → after | suites passed | commit`.

## Work units, in execution order

| WU | Title | Size | Risk | Depends |
|---|---|---|---|---|
| 1 | Audit follow-ups (latent fixes) | S | Low | — |
| 2 | Split-KV + GQA-packed decode attention | L | Medium | 1 |
| 3 | KV layout A/B (position-major) | S | Low | 2 |
| 4 | Fused short-conv kernel | M | Medium | 1 |
5 | MoE down-GEMM epilogue fusion | M | Medium | 1 |
| 6 | Prefix caching (in-place single entry) | M | Medium | 1 |
| 7 | Q8 output head | S | Low | 1 |
| 8 | Long-context validation (needle + fill-to-200k) | M | Low | 2,3 |
| 9 | Tensor-token decode loop | M | High | 7 |
| 10 | Down-GEMM grid swizzle experiment | S | Low | 1 |
| 11 | Batched continuous serving | XL | High | 6,8 |

---

## WU-1: Audit follow-ups

Latent issues found in the line-by-line audit (see the audit summary):
- `kernels/q8_grouped_gemm.py` `_q8_grouped_staticmeta_kernel`: K-block loads
  are unmasked. Add a constexpr `NEEDS_KMASK = NUM_BLOCKS % BLOCK_KB != 0`
  guard so the model shapes (72 blocks, BLOCK_KB=4) compile unchanged.
- `reference/model_reference.py:739` `_short_conv_batched` and
  `reference/static_batched_adapter.py:80` `_short_conv_batched_static`:
  history trim hard-coded to 3 rows; use `width - 1`.
- `loop/loop_executor.py` `_postprocess`: dead `fused_kernel.*` import in a
  bare `except Exception`. Remove the dead branch (or narrow the except).
- `pytest.ini` and `pyproject.toml` both define pytest config (warning);
  keep one.
- `scripts/run_tests.ps1 -Baseline` / `run_tests.sh --baseline` reference a
  nonexistent root `fused_kernel` suite; fix or drop the option.
- `benchmarks/bench_steady.py`: double prefill in the decode section.
- Update `README.md` headline numbers (stale prefill figure, KV
  quantization is no longer "deferred", current test counts).

Acceptance: no numeric change on any existing test (run the no-env suite
`pytest Inkling2minikernel_llm -q`; it was 541 passed / 25 skipped).
Commit as `WU-1 audit follow-ups`.

## WU-2: Split-KV + GQA-packed decode attention (top priority)

Problem (measured): at seq=200k one full-attention decode visit costs
6.2 ms (`bench_steady` attention section) at ~132 GB/s effective. The grid
is `(1, 24)` = 24 programs on 170 SMs, and the 3 query heads per KV head
each re-read the same KV tile.

Plan (two measured steps, either may land alone):
1. **GQA packing**: grid over `(kv_head)` (8 programs) with the 3 query
   heads looped inside one program sharing each KV tile. Verify exactness
   vs the current kernel on the same inputs (same rounding points,
   rtol 2e-2 like the eager cross-check).
2. **Split-KV (Flash-Decoding)**: grid `(kv_head, SPLITS)`; each program
   produces partial `(m, l, acc)`; a small combine kernel merges them.
   `SPLITS` is a constexpr chosen by depth bucket; `SPLITS=1` must produce
   the current code path bit-for-bit. Bypass below ~4k depth.

Files: `kernels/decode_attention.py`, call site
`reference/static_decode_adapter.py` `_attention_static`,
`tests/test_decode_attention.py`, `tests/test_kv_q8.py` (Q8 branch must
also work), `benchmarks/bench_steady.py`.

Acceptance: attention-only bench at 16k/65k/200k improves ≥2x with both
changes; exact/lossless vs eager reference (bf16 tolerances); shallow
decode (512 tokens prefill + 64 steps) regresses <2%; suites
`test_decode_attention.py test_kv_q8.py` pass; env-gated
`test_static_decode_adapter.py` passes. Commit with the bench CSV.

## WU-3: KV layout A/B

Try a position-major KV layout (e.g. `[seq, kv_heads, dim]`) for the full
slots in `_kv_views` + attention stride args; measure with the WU-2
attention bench at 16k/65k/200k. Keep only if ≥5% better; otherwise record
the negative result in the status doc and revert. Literature anchor:
arXiv:2604.21215 (secondary-source detail, verify before trusting).

## WU-4: Fused short-conv kernel

The batched/static adapters run 4 short convs per visit as
`cat + per-tap mul + add + round` (measured: `aten::cat` ≈ 6.5% of chunk
CUDA and one of the largest elementwise clusters). Write one Triton kernel
`kernels/short_conv.py` that reads history from the conv buffer, applies
taps (optionally dynamic taps), writes output and updates history in-place;
handle both static (`_short_conv_batched_static`) and decode
(`_short_conv_static`) call sites; keep the port's eager version untouched
as the oracle.

Acceptance: outputs ≤1e-5 vs current path on real weights; chunk replay
−5% or better; no shallow decode regression; existing conv tests pass.

## WU-5: MoE down-GEMM epilogue fusion

`_moe_batched_static` currently materializes `[T, 8, hidden]` from the down
GEMM, then rounds and does the weighted sum. Add an epilogue variant of
`q8_grouped_expert_gemm_capturable` that multiplies each slot's output rows
by the routing weight and reduces the 8 slots into `[T, hidden]` in the
epilogue. Keep the plain kernel as default for other callers.

Acceptance: bit-comparable to the current two-step output within bf16
rounding order (document the diff); chunk replay improvement measured;
`test_q8_grouped_gemm*` suites pass.

## WU-6: Prefix caching (in-place, single entry)

Keep the last request's KV/conv/position resident. On a new request,
compare the incoming token prefix with the cached one on the host; prefill
only the suffix starting at the matched length using
`GraphedBatchedPrefill._forward_chunk(suffix, start=matched)` (chunks of
≤512). Reset state only when the prefix doesn't match, the context is
exceeded, or a flag disables reuse. Note: each chunk's loop state is
recomputed from its own v0 (the captured bank is per chunk); continuity
lives entirely in KV/conv/position, so no bank state needs saving.

Server: `scripts/serve_openai.py` (`Engine.generate`), flag
`--prefix-cache` (default off initially), field in the usage log.
Tests: `tests/test_serve_openai.py` plus a unit test that a second request
with the same prompt+extension produces identical tokens to a cold run.

Acceptance: second-turn TTFT ≈ suffix prefill; identical greedy tokens;
suites pass.

## WU-7: Q8 output head

The head is 0.92 GB bf16 read per decode step. Quantize the head weights to
Q8_0 once at load (reuse `q8_gemv` or the static GEMV path) and compare
logits vs the bf16 head on real prompts (argmax agreement + max diff).
Keep only if agreement is exact on the tested sequences and decode
improves; measure VRAM saved.

## WU-8: Long-context validation

With `--kv-q8-full --max-len 200000`: (a) needle-in-haystack retrieval at
32k, 100k, ~190k (hide a unique fact in filler, ask it back); (b) fill to
200k then decode 32 tokens, record tok/s and `nvidia-smi` memory; confirm
no paging (allocated + reserved stay under ~34.2 GB). Record results in
`results/long-context/`. This validates WU-2/3 gains at depth and tests the
~0.9 GB allocator margin.

## WU-9: Tensor-token decode loop

Keep the sampled token on GPU: in-graph embedding gather from a
GPU-resident BF16 embedding copy (0.92 GB — only enable when the current
allocation leaves ≥1.2 GB headroom; at 200k Q8 it currently does at
~32.8 GB), in-graph argmax, sync every K tokens (K≈8) for EOS/stop checks
with rollback via the speculative snapshot machinery
(`NGramSpeculativeDecoder._snapshot/_restore`). Greedy fast path first.

Acceptance: identical greedy tokens vs the current loop for 256 tokens;
decode ms/token improvement measured; no regression when disabled;
`test_static_decode_adapter.py` passes.

## WU-10: Down-GEMM grid swizzle

Down-shape grouped GEMM runs at ~0.75 TB/s vs gate's ~1.42 TB/s. Try a
grouped launch-order swizzle (program id → (expert, out-block, token-block)
reordered so concurrent CTAs share expert weight tiles in L2), modeled on
PyTorch's persistent grouped-GEMM blog. Use the existing direct-launch
sweep harness; keep only if ≥5% at the down shape, T=512/4096.

## WU-11: Batched continuous serving (only on explicit go-ahead)

Requires a per-sequence state layout (paged KV, per-sequence conv/position),
a scheduler, and batched decode graphs. Roofline estimate at batch 8:
~2–4× aggregate, shallow contexts only (KV scales ×B). This is a project,
not a tweak; do not start without the user's approval.

---

## What NOT to do (measured dead ends, do not re-litigate)

- TMA/persistent grouped-GEMM rewrite for the gate shape: already ~80% of
  DRAM peak; ceiling ≈1.25×.
- Larger prefill BLOCK_Q/BLOCK_S: swept, default 16/32 wins at every depth
  (register pressure; L2 absorbs KV reuse).
- Persistent visit megakernel before WU-2/4/5: launch gaps are ~10% now.
- Bigger prefill chunks as a project (5–10% at best).
- Any 200k run with bf16 KV (needs ~35.9 GB → paging).
- GPU-resident embedding cache with FP32 (paging thrash; measured).
- KV sharing across loop passes (semantic rule; would change results).
- Reinventing `last_only`, the CPU-resident embedding gather, or the
  counting-sort metadata (already optimal by measurement).

## Definition of done for the takeover

Each WU: code + tests + steady-bench before/after in its commit message +
CSV under `results/`, all relevant suites green, pushed. Update
`docs/loop_development_status.md` (one bullet per WU) and, if a WU changes
the roadmap, the addendum in `docs/HANDOVER.md`. At the end of the plan,
report: table of WUs (done/deferred) with measured deltas, and the new
steady-bench baseline.
