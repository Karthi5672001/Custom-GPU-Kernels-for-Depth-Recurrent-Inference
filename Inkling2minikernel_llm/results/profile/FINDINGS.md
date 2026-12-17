# Profile findings (2026-12-16)

Full traces on `H:\profiles\` (`20261216-022611_decode_trace.json` 223 MB,
`20261216-022611_prefill_trace.json` + `20261216-023151_prefill2_trace.json`
21 MB each). Summaries alongside in this directory. Reproduce with
`benchmarks/profile_decode.py` (torch profiler; no Nsight Systems on this
box, Nsight Compute 2026.2 present but not yet used).

## Decode step (32 graphed steps, depth ~520; profiler-inflated
## 23.0 ms/step vs 15.4 ms steady-state -- ratios are the signal)

| Kernel group | Share | ms/step (profiled) |
|---|---|---|
| `_q8_static_wide_kernel` (decode MoE gate+down) | 19.6% | 4.5 |
| `_fused_qkv_postprocess_kernel` | 14.5% | 3.3 (69 µs × 48 visits) |
| Head GEMV (cuBLAS bf16 `gemvx`) | 7.8% | 1.8 |
| nvjet projections (router/output) | ~10% | 2.3 |
| `_decode_attention_kernel` | 5.3% | 1.2 |
| Message-gate kernels | ~5.7% | 1.3 |
| Elementwise tail (~2,000 tiny kernels/step) | ~20%+ | ~5 |

Takeaways: MoE GEMM is the largest single item but not dominant.
Per-visit fixed costs (`_fused_qkv_postprocess` at 69 µs for one token)
and the long tail of tiny elementwise kernels (norms/rounds/casts in the
adapter) collectively rival it. Host syncs (embedding HtoD, argmax,
logits clone) are outside CUDA time but inside the 15.4 ms wall --
WU-9's target.

## Prefill chunk (512 tokens, clean run: 95.5 ms/chunk)

| Kernel group | Share |
|---|---|
| `_q8_grouped_staticmeta_kernel` (gate+down+epilogue) | 52% |
| `_prefill_attention_kernel` | 7.4% |
| nvjet bf16 projections | ~9% |
| `_fused_qkv_postprocess_kernel` | 4.7% |
| Message-gate up/down | 7.2% |
| Elementwise tail | ~7% |
| moe_activation + slot_sum | 2.6% |

## Elementwise-tail attribution (decode-opt item 3, eager step profile)

Python stacks are not exposed by this torch build's profiler, so the
tail was attributed by ATen op name (+ input shapes). Per decode
step (eager; the graph runs the same kernels):

| Op | ms/step | kernels/step | Notable shapes (per step) |
|---|---|---|---|
| `aten::mm` | ~2.1 | 152 | real projection work |
| `aten::copy_` | ~1.7 | 2,132 | [2304] x128, [24,128] x80, [24,16] x64, [8,128] x64, [1,2304] x84, [8,2304] x64, [3072] x48 |
| `aten::mul` | ~1.0 | 920 | [3072] x16, [8,128]x[8,1] x32, [24,1] x32, [8,1152] x64 |
| `aten::cat` | ~0.45 | 112 | loop_executor packed-QKV and per-visit stacking |
| `aten::addmv_` | ~0.43 | 112 | |
| `aten::add` | ~0.32 | 352 | |
| `aten::topk` | ~0.32 | 96 | router (2/visit) |
| `aten::sum` | ~0.26 | 96 | |
| `aten::linalg_vector_norm` | ~0.21 | 144 | |
| `aten::index_copy_` | ~0.21 | 136 | KV writes (necessary) |
| sigmoid/div/clamp/reciprocal/tanh | ~1.2 total | ~600 | gate and router scalar math |

Conclusion: after the WU-4/WU-5 fusions and item 2's split-K path, the
remaining tail is a long grind of many small fusions -- each candidate
cluster measures <0.2 ms/step on its own.  Meaningful reduction needs
a per-visit kernel rewrite that absorbs the whole stream
normalisation -> projection -> gate -> round chain (multi-day work),
not one more kernel.  The top single clusters by ms/step are:
copy_/cast pairs on 2304-wide vectors (0.38), head-tensor plumbing
(24x128/8x128/24x16, ~0.41 combined), the [3072] q-stream multiply
(0.13), and router topk+sigmoid (0.32 + 0.16).

## Memory cliff (explains several "mystery" slowdowns)

Engine at max_len=8192 reserves ~30.2 GB; physical 34.2 GB minus
~2.7 GB desktop leaves ~31.5 GB. Any extra growth (extra graph pools,
retained records, 200k KV buffers) tips WDDM into paging expert
weights: grouped GEMM collapses from ~0.5 ms to ~65-96 ms/call at
100% GPU util / ~130 W. This tipped the combined decode+prefill
profile run (prefill after decode graphs built) but not either alone.
llama.cpp's leaner footprint avoids the cliff entirely at 200k.
