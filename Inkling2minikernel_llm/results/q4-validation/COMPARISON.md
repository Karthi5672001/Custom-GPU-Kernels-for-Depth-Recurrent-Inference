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
| 100k | ours Q4, full stack | 2053 | 101.6 | **speed-only**: opt-in CUDA kernels, whose quality is unacceptable (NLL 16.48 vs 2.12) |
| 100k | ours Q4, default | 2349 | **84.1** | 11.89 ms median, 23.8 GB; the quality-path comparison |

Takeaways:

- Decode, default-quality path: llama.cpp is faster at short context
  (128 vs ~86 tok/s, 1.49x) and at 100k (95.3 vs 84.1, 1.13x) -- but
  the gap shrinks with depth because 40 of our 48 visits run on a
  constant-cost sliding ring while llama.cpp's linear KV grows.
- The opt-in CUDA kernels reach 101.6 tok/s at 100k but are rejected
  on quality at Q4 as they were at Q8: teacher-forced NLL 16.48 /
  top-1 1/64 vs the default 2.12 / 34/64 (scripts/quality_protocol.py).
  The 101.6 figure is speed-only, not an equal-quality comparison.
- Prefill: ours is faster at 4.7k (~4x) and level at 100k
  (2349 vs 2211 tok/s).
- Memory: ours 23.8 GB at 100k (KV-Q8); llama.cpp f16 KV at 100k
  is ~10 GB on top of the 17.5 GB weights.
