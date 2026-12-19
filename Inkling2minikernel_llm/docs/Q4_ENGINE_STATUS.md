# Q4 engine status (2026-12-18)

The Q8_0 checkpoint was deleted; the engine now targets the Q4_K_M GGUF.

- **Checkpoint:** `K:\LM Studio\lmstudio-community\Inkling-2-Mini-GGUF\Inkling-2-Mini-Q4_K_M.gguf`
  (17.48 GB, 704 tensors). Type mix: F32 478, Q4_K 189, Q6_K 13, Q8_0 12,
  Q5_0 12. `ffn_gate_up_exps` is Q4_K; `ffn_down_exps` is Q8_0 in layers
  0-5, 8, 11, 14, 17, 20, 23 and Q5_0 elsewhere; `attn_v` is Q6_K/Q4_K
  mixed; `output.weight` is Q6_K.
- **Correctness:** `scripts/validate_gguf.py` passes, and the fp32
  reference port matches llama.cpp's greedy continuation 16/16 tokens on
  the same prompt (`results/q4-validation/NOTE.md`).
- **Loader:** dequantizes F32/BF16/F16/Q8_0/Q5_0 and K-quants
  Q4_K/Q5_K/Q6_K; `q4k_expert_blocks` splits a Q4_K expert into
  qs/sc/mn/d/dmin; `q5_0_expert_blocks_as_q8` re-expresses Q5_0 exactly
  as Q8_0 blocks (q5 fits int8 with the same fp16 scale).
- **Kernels:** `kernels/q4k_grouped_gemm.py` has the static grouped
  expert GEMV (narrow and wide tiles). Measured at the 128-expert
  2304x2304 decode shape: 26.1 us (Q4_K narrow) vs 31.5 us (Q8_0), 1.2x.
- **Decode engine:** `StaticDecodeAdapter(q4k_experts=True)` keeps the
  experts resident in VRAM (Q4_K gate_up, Q8-form down) indexed by raw
  expert id (capture-safe, no gather). Measured 12.60 ms/token
  (79.4 tok/s) at `max_len=8192` from a cold depth, 21.7 GB allocated;
  the steady bench at depth 512 measures 13.84 ms/token (72.2 tok/s).
  After the Q6_K head GEMV (item 3): 12.17 ms (82.2 tok/s). With the
  opt-in CUDA kernels rebuilt (item 5): **10.70 ms (93.4 tok/s)**.
  After the item-1 consolidation slices (cast cleanup, identity-tau
  skip, fused L2-clip/RMS kernel): **11.66 ms median (85.7 tok/s)**
  default, kernel time 11.01 ms/step (down from 13.66, -19%); with the
  opt-in CUDA kernels on top: **9.93 ms (100.7 tok/s)**.
  llama.cpp on the same Q4 file measures 128 tok/s at ~4.7k but 95.3
  at 100k (its KV grows), while ours stays flat (~12.9 ms at 100k), so
  at long context the two are at parity and at short context
  llama.cpp still leads.
- **Prefill:** graphed Q4_K prefill works (96.4 ms for 512 tokens =
  5.3k tok/s, 1.66 s for 8192 = 4.9k tok/s) via the Q4_K grouped GEMM
  and the Q8-form down weighted-sum kernel over resident blocks.
- **Head:** the Q8 head kernel falls back to the BF16 head for Q6_K
  `output.weight`.

## Next session (2026-12-19)

- **Read the literature first** for new ideas before more kernel work:
  rounding-fence exact fusion (arXiv:2611.05150 / ExactLoop), MoE
  decode kernels and expert-resident streaming, quantized GEMV block
  formats, long-context attention kernels (paged/split-KV flash
  decode), CUDA-graph capture pitfalls, and micro-batching for
  serving.
- Remaining list items with headroom: decode attention at depth
  (item 6) and batched serving (item 7); the rest measured flat.

Open items: rebuild the opt-in CUDA extensions (INK2_CUDA_GEMV /
INK2_QKV_M1) in the proper VS+CUDA env and re-measure at Q4; a proper
same-workload llama.cpp Q4 comparison; re-run the quality protocol
(teacher-forced NLL / top-1) at Q4.
