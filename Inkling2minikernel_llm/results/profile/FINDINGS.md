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

## Memory cliff (explains several "mystery" slowdowns)

Engine at max_len=8192 reserves ~30.2 GB; physical 34.2 GB minus
~2.7 GB desktop leaves ~31.5 GB. Any extra growth (extra graph pools,
retained records, 200k KV buffers) tips WDDM into paging expert
weights: grouped GEMM collapses from ~0.5 ms to ~65-96 ms/call at
100% GPU util / ~130 W. This tipped the combined decode+prefill
profile run (prefill after decode graphs built) but not either alone.
llama.cpp's leaner footprint avoids the cliff entirely at 200k.
