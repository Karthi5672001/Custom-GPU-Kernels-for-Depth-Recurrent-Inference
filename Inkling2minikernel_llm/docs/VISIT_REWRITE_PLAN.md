# Per-visit decode kernel rewrite (plan)

Date: 2026-12-17. Branch `feature/loop-kernel`. Grounded in
`results/profile/FINDINGS.md` (ATen op+shape attribution) and
`docs/DECODE_OPT_PLAN.md` (item 3 conclusion).

## Why a rewrite

After WU-4/WU-5 fusions and the decode-opt items, the decode tail is
~400 small op instances per visit.  The attribution shows the largest
clusters are the model's **load-bearing bf16 rounding points** (8
`[2304]` copies/visit = 4 rounds x 2 casts: gate-up, activation,
down, weighted sum), head-tensor plumbing (`[24,128]`, `[8,128]`,
`[24,16]`), and gate/router scalar math.  They cannot be elided
without changing numerics; each must be absorbed into its producing
kernel, or the producing chain merged into one bigger kernel.

Target: ~1.5-2 ms/step off decode (~14.4 -> ~12.5-13 ms/token).
Each stage is kept only if the steady bench improves and the gated
suites stay green; rollback is per stage (flags).

## Stages (each: backup, reference test, gated suite, steady bench, commit)

1. **GEMM-epilogue rounds (biggest).**  Add `STORE_BF16` /
   fp32-out epilogue variants to `q8_grouped_expert_gemm_static`
   (decode MoE), the projection sites in `_moe_cuda_single` and the
   attention output projection, so `_round` after each GEMM becomes
   an in-register store instead of 2 cast kernels.  Must preserve the
   exact rounding point semantics (round(acc) in bf16 mode).
   Acceptance: value-identical outputs (bf16 round of the same fp32
   acc), >=0.3 ms/step.
2. **Residual round-delta.**  One kernel for
   `round_bf16(residual + ffn_out) - residual` (4 kernels -> 1),
   used in `moe_fn` tails.  Acceptance: bit-identical, >=0.1 ms/step.
3. **Packed-QKV cat removal.**  REJECTED after implementation:
   writing q/k/v directly into one cached packed buffer (strided
   views, `q_out/k_out/v_out` params) is bit-identical within a
   visit but ALIASES retained records -- `AttentionInputs` escapes
   the visit, so later visits overwrite earlier records
   (test_loop_executor caught it: 97.9% mismatch).  Per-visit
   buffers would cost ~500 MB at prefill T=512.  The cat stays.
   (Gate/router scalar chain: done -- router fusion, `793c0c9`.)
4. **Gate/router scalar chain.**  Fuse sigmoid+bias+renorm into the
   existing gate kernels; keep `torch.topk` (CUDA tie-breaking is
   implementation-defined and a custom kernel cannot guarantee
   matching it -- do not replace topk).  Acceptance: bit-identical.

## Status

- **Same-session A/B (2026-12-18, degraded environment)**: decode
  19.08 ms/token (52.4 tok/s) default vs 15.20 ms/token (65.8 tok/s)
  with `INK2_CUDA_GEMV=1` -- the combined CUDA path is certified
  1.26x faster on decode (clean-session pair: 13.98 vs 11.67 ms =
  1.20x). Absolute values swing +-25% between sessions with identical
  code; compare only same-session pairs. llama.cpp baseline on the
  same workload family: 8.3 ms/token (119-120 tok/s). The goal of
  meeting it is NOT met.
- **Stage 1 remainder (stream-norm -> projection -> gate single
  kernel): the gate half is DONE** (`cce2bd1`: attention-gate epilogue
  fused, bit-exact, oracle 4/4, A/B decode 14.04 vs 14.23 ms).
- **Q/rel/K clip epilogue fusion: REJECTED (capture-illegal).** Kernel
  is bit-exact in isolation, but launching it inside the decode graph
  capture raises `cudaErrorStreamCaptureUnsupported`
  (cuStreamSynchronize). Reproduced twice: with `torch.empty` output
  AND with preallocated static per-site buffers -- so it is not the
  allocation. Not isolated further; do not retry without a new idea
  (e.g. warming every constexpr combination explicitly, or checking
  whether the launcher's metadata init syncs on first capture-time
  launch of a new kernel in this stream). The norm->projection halves
  are already fused (`qkv_stream_norm_apply`,
  `fused_qkv_projection_postprocess`).
- **Third attempt (in-place tau-scale kernel only, keeping torch
  clip): also fails the oracle suite in-engine**, while the isolated
  capture test of the same kernel passes -- so the failure is
  specific to launching these new kernels inside this engine's
  captured region, not to the kernel code or allocations. The
  attention-gate fusion (`cce2bd1`) is the only epilogue fusion in
  this chain that captured successfully. Further isolation needs a
  focused session (compare capture with the kernel at one site vs
  another; check launcher metadata init).
- **Stage 1 (GEMM-epilogue rounds + fused activation in the decode
  MoE): DONE** (`_moe_decode_static` in `static_decode_adapter.py`,
  `row_weights`/`round_bf16` epilogue on `_q8_static_wide_kernel`).
  Validated against the port oracle (`test_static_decode_adapter.py`
  4/4) and a bit-exact weighted-epilogue unit test.  Measured effect:
  decode 14.41-14.52 avg -> 14.35-14.55 avg (~0.05-0.1 ms, within
  noise; target of 0.3 ms NOT met).  Kept: oracle-exact, strictly
  fewer kernels, never slower in any run.
- **Remaining stages 2-4: deferred.**  Evidence from stage 1 and the
  attribution says each tail kernel is ~1 us and largely overlaps with
  compute; the profile's ~5 ms tail estimate was profiler-inflated.
  Expected combined value of stages 2-4 is now well under 0.3 ms.
  Do not continue without a new reason (e.g. a workload where the
  tail share grows).

## Compute cost

CPU-bound overall; GPU used in short validation bursts only
(unit tests seconds, gated suite ~5 min, steady bench ~4 min per
stage): ~1-2 h GPU across the whole rewrite, one engine at a time.
No long background runs, no new disk artifacts beyond bench CSVs.

## Do not

- Do not replace `torch.topk` (tie-breaking mismatch risk).
- Do not elide rounding points (they are load-bearing).
- Do not touch protected baseline kernels; keep the packed QKV
  postprocess as the final Q/K/V stage.
- Do not batch several stages in one commit (attribution breaks).

## Capture bisect (tau-round kernel) -- state at 2026-12-18

Harness: `INK2_TAU_SITE=q|rel` env switch in
`reference/static_decode_adapter.py` (default empty = baseline; the
tau-round kernel is `kernels/tau_round.py`).  Probe results, each a
single `test_graphed_decode_matches_monolithic_greedy` run:

| INK2_TAU_SITE | Result |
|---|---|
| (unset) | baseline passes |
| `q` | capture fails: cudaErrorStreamCaptureUnsupported |
| `rel` | capture fails: cudaErrorStreamCaptureUnsupported |

So it is kernel-specific, not site-specific -- and a single-launch
capture of the SAME kernel in isolation succeeds.  Follow-up probes
(2026-12-18): capturing the tau kernel **48 times in one isolated
capture also succeeds** (gate kernel control likewise), so repetition
is not the trigger either.  The failure only occurs inside the
engine's capture region, which points at a launch-time JIT on first
capture-time launch (e.g. a specialization-key difference between
the warmup launch and the captured launch -- pointer alignment or a
scalar-1 specialization -- where the launcher synchronizes to
compile).  Remaining hypotheses for the next session: (a) dump
`_tau_round_kernel.device_caches` at capture time to see whether a
new specialization is compiled exactly then; (b) TRITON_DEBUG=1
during the failing capture to log the compile; (c) Triton global
scratch allocation in the launcher (check
`global_scratch_size` in the compiled metadata).  The gate kernel
(`attn_gate.py`) captures fine at a nearby site, so a Triton launch
per se is legal here.

Update (same day): the scratch probe is DONE -- both the tau and
gate kernels compile to exactly one variant with
``global_scratch_size=0 shared=0``, so global scratch is ruled out,
and ``TRITON_DEBUG=1`` produced no Triton log output in this build
(no compile evidence either way).  The tau kernel is compile-level
indistinguishable from the gate kernel, captures fine x48 in
isolation (in-place included), and fails only inside the engine
capture at either site.  Remaining lead: dump
``device_caches[0][0]`` keys at capture time in-engine to check for a
specialization-key miss (pointer alignment / scalar-1 specialization)
that would force a JIT at capture.  Alternatively sidestep: fold tau
into an existing capturing kernel (e.g. decode_attention's q load with
the bf16 round point preserved) instead of adding a new launch.
