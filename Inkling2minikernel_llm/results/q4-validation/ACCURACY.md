# Accuracy: ours vs llama.cpp Q4 (2026-12-19)

Protocol: 4 prompts (32-token prefixes from the project docs), llama.cpp
generates 256 greedy tokens per prompt; **both engines' NLL is then
computed on the identical 1,024-token sequences** (llama.cpp from its own
per-token logprobs, ours by teacher-forcing the same ids through the
default engine path). Top-1 is ours only (llama.cpp's API exposes no full
distribution on prompt tokens).

| doc | n | llama.cpp NLL | our NLL | our top-1 | first greedy divergence |
|---|---:|---:|---:|---:|---:|
| loop_development_status.md | 256 | 0.3307 | 0.3413 | 0.961 | 12 |
| HANDOVER.md | 256 | 0.6970 | 0.7604 | 0.926 | 5 |
| PLAN_FINAL_REPORT.md | 256 | 0.6780 | 0.7250 | 0.906 | 28 |
| CUDA_DECODE_ENGINE_PLAN.md | 256 | 0.7981 | 0.8518 | 0.875 | 0 |
| **total** | **1024** | **0.6259** | **0.6696** | **0.917** | |

Read:

- Same weights, so the 0.044-nat NLL gap is kernel numerics: llama.cpp's
  Q4 dot kernels are slightly closer to the exact result on these
  sequences (perplexity 1.87 vs 1.95, +4.4%).
- Both are in the same BF16-tolerance class; our fp32 reference port
  matches llama.cpp's greedy output exactly on a separate check, so the
  gap comes from our reduced-precision fast paths, not the port's math.
- Greedy continuations diverge after 0-28 tokens - the documented BF16
  rounding chaos over 48 visits - so token-level agreement is not a
  meaningful accuracy metric beyond a few steps; NLL over long
  sequences is.
- The opt-in CUDA kernel path is far worse (NLL 16.5 / top-1 1/64 on the
  64-token protocol) and is excluded from all comparisons.
