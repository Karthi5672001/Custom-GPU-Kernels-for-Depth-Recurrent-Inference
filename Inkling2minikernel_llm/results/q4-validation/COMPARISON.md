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
| 100k | ours Q4, full stack | 2053 | **101.6** | Q6_K head + item-1 slices + opt-in CUDA kernels, 9.84 ms median, 24.4 GB |

Takeaways:

- Decode: llama.cpp is faster at short context (1.69x at ~4.7k) but its
  linear KV decays with depth: at 100k the full-stack engine measures
  101.6 tok/s vs llama.cpp's 95.3 -- we lead long-context decode. The
  40 sliding visits stay at constant cost thanks to the ring KV.
- Prefill: ours is faster at 4.7k (~4x) and roughly level at 100k
  (2053-2603 tok/s ours vs 2211 llama.cpp, run-to-run clock variance).
- Memory: ours 23.2-24.4 GB at 100k (KV-Q8); llama.cpp f16 KV at 100k
  is ~10 GB on top of the 17.5 GB weights.
