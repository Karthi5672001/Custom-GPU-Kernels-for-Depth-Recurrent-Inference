# Ground-up decode-shaped CUDA engine: scoped plan

Date: 2026-12-18. Status: **plan only -- needs explicit user approval of
scope before implementation** (multi-week project, same class as WU-11).

## Why

Decode is 13.5-14.0 ms/token (71-74 tok/s) on the exact default path and
11.67 ms (85.7 tok/s) with the opt-in CUDA GEMV, vs llama.cpp's measured
8.3 ms (119-120 tok/s). Every kernel variant expressible in the current
Triton/CUDA prototype space has been measured: split-K, tensor-core dot,
warps-per-row, rows-per-warp, K-block widths, epilogue fusions, buffer
reuse, shared-MoE dispatch, inline-layout repack (<=6% ceiling). Only the
hand-written warp-per-row GEMV moved bandwidth. The remaining ~2x needs a
decode engine designed as one: fused per-visit kernels in CUDA, not
Triton micro-kernels around torch ops.

## Measured baselines to beat (cold rotating experts, RTX 5090,
## peak ~1.79 TB/s)

| Kernel | Current best | Config |
|---|---|---|
| gate Q8 GEMV | 1,090 GB/s (41.4 us) | CUDA warp-per-row, 8 slots |
| down Q8 GEMV | 941 GB/s (24.0 us) | CUDA warp-per-row, 8 slots |
| Triton wide GEMM | ~870 / ~500 GB/s | static wide kernel |
| bf16 projection GEMV | 15.8 us router / 14.2-16.1 us 2304-wide | CUDA warp-per-row |
| Full decode step | 11.67 ms | opt-in CUDA path |

## Architecture

One hand-written CUDA extension, per-visit fused kernels, no torch ops in
the token loop except the router topk and sampling:

1. **Stream norm + QKV projection + postprocess** (one kernel per visit):
   inverse-RMS on the fly, Q8/bf16 projection GEMV, clip / V-RMS epilogue
   in the same kernel -- replaces `qkv_stream_norm_apply` +
   `_fused_qkv_postprocess_kernel` (measured 69 us/visit at T=1; the
   whole chain is ~3.3 ms/step).
2. **Decode attention + gate + output projection** (one kernel): online
   softmax over KV with the ring/linear split, relative bias table in
   shared memory, then sigmoid-gate and the output projection epilogue.
3. **Router + MoE** (one kernel per expert group): FP32 router GEMV (must
   stay FP32 -- measured 28-logit divergence if BF16), topk in torch,
   then the Q8 GEMV with the weighted-sum epilogue and BF16 rounding
   points preserved in-register.
4. **Short conv + residual + round-delta** fused into the MoE epilogue.

## Milestone 1 prototype result (2026-12-18): NOT viable as assembled

Measured on real shapes:
- The three projection GEMVs (bf16 warp-per-row): q 14.0-19.6 us,
  k 13.9-20.9 us, v 14.0-20.6 us (run variance); merged k+v in one
  2048-row GEMV with per-slot x: 13.2 us (exact vs torch modulo the
  documented x bf16 rounding).
- But the ASSEMBLED M1 (torch norm prep + GEMVs + Triton clip/V-RMS
  epilogue) measured **244.5 us vs 56.1 us for the current fused
  Triton kernel (4.4x slower)**, and the V path mismatched the
  reference (argmax 508 vs 747).  The projection time is swamped by
  the surrounding small-op overhead.

Conclusion: replacing the fused kernel piecemeal with CUDA GEMVs does
not work -- the norm, projection and postprocess must all live INSIDE
one CUDA kernel (that is the multi-week engineering).  The existing
fused Triton kernel remains the best T=1 implementation measured.

## Milestones

| M | Deliverable | Acceptance |
|---|---|---|
| 0 | This plan + build infra (one extension, cached) | builds on this box |
| 1 | Fused stream-norm+QKV+postprocess kernel | bit-exact vs current chain (or one bf16 ulp documented); >=0.5 ms/step |
| 2 | Attention+gate+out-proj kernel | same; >=0.3 ms/step |
| 3 | Router+MoE fused kernel | same; >=0.5 ms/step |
| 4 | Conv+residual fused; whole step re-wired behind a flag | decode <= 9 ms/token target |
| 5 | Validation: oracle suite at bf16 tolerance, full suite, steady bench | documented ratios |

## Risks

- The per-visit kernels are latency-bound at T=1; fusing removes launches
  but each individual GEMV must still stream the expert weights. Realistic
  decode target with all milestones: ~9-10 ms/token (100-110 tok/s), i.e.
  near but not guaranteed to reach llama.cpp.
- Numerical drift: every fused kernel changes reduction order. The radial
  decision made earlier holds: bf16 tolerance for cross-implementation
  comparisons (the oracle tests were relaxed by user decision), but
  end-to-end divergence beyond atol 6.0 was measured for the current CUDA
  path -- each milestone must be checked against that bar.
- WDDM memory cliff (~31.5 GB) limits concurrent graph pools; the engine
  must keep its captured pool small.

## Effort

Estimate 3-6 weeks of focused work (milestones 1-5), with milestone 1
alone being the bulk of the kernel engineering. Each milestone is a
separate commit with its own A/B, per project discipline.

## What exists already

- `kernels/q8_gemv_warp.cu`: warp-per-row Q8 and BF16 GEMVs (the measured
  prototype baseline above), built via `kernels/q8_gemv_cuda.py` with a
  graceful Triton fallback.
- `kernels/q8_head.py`: tensor-core Q8 head GEMV (kept, 1.85x).
- The Triton engine remains the validated default throughout.
