# LM Studio measurement in bench.csv is anomalous — do not cite as representative

Measured in that run (same prompt, temp 0, 19 prompt tokens, 64 completion tokens):

- LM Studio API (`thinkingmachines/inkling-2-mini` loaded by user, load settings
  not captured): **1.18 tok/s** (warm-up 8 tokens also took 11.19 s, so this was
  sustained decode collapse, not first-token latency).
- Improved engine (`serve_openai.py`, `--max-len 1024`): **56.15 tok/s**.

Published stock llama.cpp figures for this model are 13–28 tok/s even on
8 GB cards with partial CPU-MoE offload (e.g. NVIDIA L4, Q8_0 + 18 GiB MoE
cache: 15.6 tok/s stock, 25.8 tok/s with the shared-expert-cache fix,
llama.cpp issue #32744; RTX 5060 laptop 8 GB: 23.1 tok/s before tuning,
37.2 tok/s patched, UD-Q3_K_XL). 1.18 tok/s is ~10–25x below the worst
published stock figure, so that load must have been in a pathological
configuration (most likely experts not resident: partial GPU offload and/or
the per-pass MoE-cache duplication bug, possibly compounded by a large
configured context eating VRAM). The user's own GUI figure for LM Studio
on this machine is ~30 tok/s, consistent with the published stock range.

The "47.58x" ratio from this CSV must not be quoted as an engine comparison.
Re-measure LM Studio with GPU offload Max, ctx 4096, flash attention on,
VRAM residency verified via `nvidia-smi`, before drawing any conclusion.

## Addendum: properly configured direct measurement

LM Studio's bundled backend binary
(`~/.lmstudio/extensions/backends/llama.cpp-win-x86_64-nvidia-cuda12-avx2-2.86.1/llama-server.exe`,
reports `1.1.0-dev build 1 commit 59b7165`) runs standalone once the vendor
CUDA DLLs are on PATH, from the backend directory:

```
.\llama-server.exe -m "K:\LM Studio\lmstudio-community\Inkling-2-Mini-GGUF\Inkling-2-Mini-Q8_0.gguf" --host 127.0.0.1 --port 1234 -ngl 999 -c 4096 -fa on
```

Measured with the identical short protocol (19 prompt tokens, 64 greedy
tokens): 0.601 s = **106.5 tok/s wall**, server eval timing **114.7 tok/s**.
On the realistic workload (4,773-token prompt, 512 tokens):
prefill **3,757 tok/s**, decode **121.7 tok/s**, total 5.52 s
(`results/realistic-workload/bench.csv`). The 1.18 tok/s GUI/API figure
above is superseded by these numbers; the gap to the improved engine is
~1.9x on short decode and ~27x on prefill, not 47x.

## Re-measurement after WU-2..WU-6 (2026-12-15)

Same protocol and prompt (4,773 tokens -> 512 greedy tokens;
`results/realistic-workload/bench.csv` overwritten):

- llama.cpp direct: **5.64 s** total, prefill 3,473 tok/s, decode
  120.6 tok/s (unchanged from before).
- Improved engine: **12.05 s** total, prefill 1,738 tok/s
  (2.75 s for the 4,773-token prompt), decode 55.0 tok/s.

Glow-ups since the previous improved measurement (10.68 s / prefill
4,524 tok/s derived): none on this workload — decode improved
53.2 -> 55.0 tok/s (pair-derived, within noise) while the derived
prefill figure is now slower. Note the earlier 4,524 tok/s was a
pair-subtraction estimate (t8 - 8/decode_rate); direct in-process
timing of the same prompt now measures 2.4-2.75 s prefill
(~1,700-2,000 tok/s) with real-text routing vs 0.97 s with
pattern-token routing, so treat the old derived number as
optimistic. Steady bench (same prompt's first 512 tokens,
in-process) remains prefill512 92.3 ms; per-token prefill cost
grows with depth (full-attention reads), which the 4,773-token
prompt exposes more than the 512-token steady slice.

Measurement hazard found: servers launched via PowerShell
`Start-Process` from the agent shell session ran ~20x slower on
prefill (CPU job-object throttling); the same server launched
normally measured as above. Always launch bench servers in the
foreground shell.
