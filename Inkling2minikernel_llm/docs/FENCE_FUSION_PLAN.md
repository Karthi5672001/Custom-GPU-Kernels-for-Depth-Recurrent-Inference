# Rounding-fence exact fusion: implementation plan

Date: 2026-12-18. Branch `feature/loop-kernel` @ `e1b896e` + follow-ups.
Grounding: arXiv:2611.05150 (ExactLoop) independently reproduced our
measurements on looped models: kernel count, not kernel work, sets
batch-1 time; exact fusion behind rounding fences gives 1.11-1.59x
with 1014/1014 requests identical; approximate fusion was no faster and
violated their accuracy rule -- matching our measured decorrelation of
the fast path.  This plan adopts their recipe to our codebase.

## Context: we will be working against LM Studio at Q4

The comparison target is LM Studio running the Q4 quantisation.
Consequences for this work:

- Comparisons must be quant-vs-quant (Q4 vs Q4) and same-session.
- We do NOT yet have a Q4 GGUF locally (disk: K: ~10.5 GB free, a Q4
  file is ~14-15 GB) -- running our engine at Q4 is blocked on space
  until one is freed.  This plan's stages 1-4 are quant-agnostic
  (they concern rounding points in fused epilogues) and proceed now
  on the Q8 checkpoint; the Q4 A/B is stage 6.
- At Q4 the expert weight stream halves, so fixed overhead (~1.5-2 ms
  of our step) becomes a larger share -- the fence work's payoff
  grows.  It also makes exactness *more* fragile (coarser weights ->
  more near-ties), which is exactly why the fence approach (exact by
  construction) beats tolerance-based approaches.

## The core problem it solves

Our fusions were rejected on exactness or memory grounds.  The paper's
diagnosis of the exactness half applies to us: Triton/LLVM keeps an
fp32 product live across `.to(bf16).to(fp32)` and contracts
`a*b+c` into an FMA, so a fused kernel can silently compute
`round(r + w*n)` while the reference computes `round(r + round(w*n))`
-- the double-rounding trap our residual-delta fusion had to be
checked against.  A rounding fence is an inline PTX instruction
(`cvt.rn.bf16.f32`, `mul.rn.f32`) that performs one IEEE rounding the
compiler cannot see through, so it can neither drop nor merge it.

## Stages

Each stage: backup -> reference/bit-exact test -> oracle suite ->
same-session bench A/B -> commit (one per stage).

1. **Fence toolkit** (`kernels/rounding_fence.py`):
   `fenced_bf16_round(x)` via
   `tl.inline_asm_elementwise("cvt.rn.bf16x2.f32 $0,$1,$1; cvt.f32.bf16 $0,$0;",
   constraints="=r,r", ...)` and `fenced_mul(a, b)` via `mul.rn.f32`.
   Test: bit-equal to `x.to(bf16).float()` on random values AND on
   values one ulp either side of rounding boundaries (adversarial).
2. **Diagnose the capture failure** (blocks any new Triton kernel in
   the decode graph).  Use the committed bisect harness
   (`INK2_TAU_SITE`).  Known leads: first-capture-time launch of a new
   kernel; specialization key; graph pool.  A fence kernel is a new
   kernel, so this must be resolved first if fences are to run in
   graphs.  Fallback: fuse only in eager paths until fixed.
3. **Fenced residual-delta**: implement
   `delta = fenced_round(residual + fenced_round(weights * norm_out))
   - residual` matching torch's exact chain, bit-exact test vs torch.
4. **One-kernel RMSNorm**: replicate PyTorch's summation order (W
   lanes per row, four strided accumulators, halving tree) with
   fences on epsilon-add/rsqrt/scale.  Bit-exact vs torch required.
5. **Projection concatenation** (from the paper, bitwise on cuBLAS):
   run q/k/v as one GEMM and gate/up as one GEMM per visit where our
   shapes allow -- measured -12% decode GPU time in their case.
6. **Q4 A/B** (needs a Q4 GGUF on disk): re-run the comparison
   protocol against LM Studio at Q4 and record.

## Success criteria

- Every kept stage: bit-exact vs the reference chain (fences make this
  the norm, not a hope), oracle suite green, bench A/B not worse,
  cumulative decode improvement recorded in results/steady-bench/.
- Goal alignment: even a perfect outcome is bounded by the large-model
  overhead share (~10-15% here); this plan is about closing measured
  exact-path gains, not reaching llama.cpp's 2x.

## Risks

- Inline asm is PTX/NVIDIA-only (fine here) and may inhibit vectorisation
  around the fenced op -- measure per kernel.
- The graph-capture failure (stage 2) is unexplained; fences do not fix it.
- Q4 checkpoint availability is a hard blocker for stage 6.
