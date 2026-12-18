# Q4 equal-quant comparison: ours vs llama.cpp (2026-12-18)

Both engines on the same file (`Inkling-2-Mini-Q4_K_M.gguf`), same prompt
family (`docs/loop_development_status.md`), greedy, RTX 5090.
llama.cpp = LM Studio's bundled `llama-server.exe` 2.86.1 CUDA backend,
`-ngl 999 -fa on`; ours = `serve_openai.Engine` (Q8 KV full-slot mode at
100k).

| Context | Engine | Prefill tok/s | Decode tok/s | Notes |
|---|---|---:|---:|---|
| ~4.7k | llama.cpp Q4 | 1250 | 128.0 | 4668 prompt, 512 gen, 7.7 s |
| ~4.7k | ours Q4 | ~4900 steady | 75.9 | 13.17 ms/token; 630 tok/s incl. one-off graph build |
| 100k | llama.cpp Q4 | 2211 | 95.3 | 100037 prompt, 32 gen, 45.6 s, f16 KV |
| 100k | ours Q4 | 2603 | 77.5 | 12.91 ms/token, 38.4 s, 23.2 GB allocated |

Takeaways:

- Decode: llama.cpp is faster, by 1.69x at ~4.7k and 1.23x at 100k. The
  gap narrows with depth because our sliding-window ring keeps 40 of 48
  visits at constant cost while llama.cpp's linear KV grows.
- Prefill: ours is faster, ~4x at 4.7k and 1.18x at 100k (prefill
  attention is quadratic for both, but our per-visit cost is lower).
- The earlier 91 tok/s figure for llama.cpp was a shallow short-run
  artifact; at 128 tok/s (4.7k) the Q8-era "~2x decode gap" is really
  ~1.7x at Q4.

Memory: ours 23.2 GB allocated at 100k (KV-Q8); llama.cpp f16 KV at
100k is ~10 GB on top of the 17.5 GB weights.
