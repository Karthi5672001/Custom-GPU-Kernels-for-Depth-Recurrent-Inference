# Q4_K_M validation (2026-12-18)

Checkpoint: `K:\LM Studio\lmstudio-community\Inkling-2-Mini-GGUF\Inkling-2-Mini-Q4_K_M.gguf`
(17.48 GB, 704 tensors). Type mix: F32 478, Q4_K 189, Q6_K 13, Q8_0 12,
Q5_0 12 (no Q5_K). `ffn_gate_up_exps` is Q4_K; `ffn_down_exps` is Q8_0 in
layers 0-5, 8, 11, 14, 17, 20, 23 and Q5_0 in the rest; `attn_v` is
Q6_K/Q4_K mixed.

Header/dequant/slice checks: `scripts/validate_gguf.py` -> OK (Q4_K and
Q6_K samples finite, overlapping outer slices bit-exact).

Greedy token match vs `llama-server.exe` (2.86.1 CUDA backend, same file,
`-ngl 999 -c 4096 -fa on`), prompt "The capital of France is" (5 tokens),
16 new tokens, temperature 0:

- llama.cpp: `152717,13,68014,32,13,220,4647,166805,198,33,13,158451,166805,198,34,13`
  (decode 91.1 tok/s)
- ours (fp32 reference port, generic MoE fallback): identical 16/16 ids,
  text `' Paris.\n\nA. Proper noun\nB. Common noun\nC.'`, 246.81 s total
  (~15 s/token) -- correctness only, not a speed path.

Scripts: `scripts/validate_gguf.py`, `scripts/reference_greedy.py`.
