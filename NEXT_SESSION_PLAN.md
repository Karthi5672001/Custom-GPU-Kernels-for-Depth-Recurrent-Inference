# Resume Plan — Inkling 2 Mini GPU Kernels

## Resume this OpenCode session

- **Session ID:** `ses_da2f06fafffe4JE8QpLok4JrZ4`
- **Continue it:**
  ```powershell
  cd C:\Users\Karthi\recurrent_depth_gpu_kernels
  opencode --session ses_da2f06fafffe4JE8QpLok4JrZ4
  ```
- **Fork instead (keep original untouched):** add `--fork`
- **Or continue most recent:** `opencode --continue` (`-c`)
- Docs: https://opencode.ai/docs/cli/ (session flags verified against the
  installed CLI: `--session/-s`, `--continue/-c`, `--fork`, `--replay`)

## Repo state at handoff

- Branch `feature/loop-kernel`, HEAD `42de581`, **pushed, tree clean**
- Tests (no GGUF env): **524 passed / 22 skipped** (GPU venv),
  **228 passed / 318 skipped** (system CPU Python)
- Env-gated real-checkpoint suites pass with `INKLING_GGUF_PATH` set
- Canonical status doc: `Inkling2minikernel_llm/docs/loop_development_status.md`

## Environment (this Windows PC — nothing to reinstall)

| Piece | Location |
|---|---|
| GPU venv (torch 2.15+cu134, Triton 3.9, regex) | `C:\Users\Karthi\triton-venv\Scripts\python.exe` |
| CUDA toolkit 13.3 (`nvcc`, sm_120a) | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3` |
| Checkpoint (Q8_0, 25.9 GB) | `K:\LM Studio\lmstudio-community\Inkling-2-Mini-GGUF\Inkling-2-Mini-Q8_0.gguf` |
| CUTLASS clone (only for CUTLASS experiments) | was `Temp\opencode\cutlass` (**deleted to free disk; re-clone if needed**) |

⚠️ **Disk:** C: ≈4 GB free, K: ≈16 GB free at handoff — both tight.
Triton/torch caches were redirected to
`K:\LM Studio\lmstudio-community\Inkling-2-Mini-GGUF\.cache\` during the
last session (`TRITON_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`). Keep ≥10 GB
free on C: before long bench runs or compiles fail intermittently.
⚠️ **VRAM:** graphed paths need ~32 GB (preload_all experts 26 GB +
params + heads). Close other GPU apps (incl. LM Studio) first.
⚠️ **Thermals:** sustained-load clocks vary token times ~2× (23↔59 ms);
use same-session relative comparisons, not absolute cross-run numbers.

## Run it

```powershell
cd C:\Users\Karthi\recurrent_depth_gpu_kernels\Inkling2minikernel_llm
$env:INKLING_GGUF_PATH = "K:\LM Studio\lmstudio-community\Inkling-2-Mini-GGUF\Inkling-2-Mini-Q8_0.gguf"

# Tests
& C:\Users\Karthi\triton-venv\Scripts\python.exe -m pytest -q

# Text demo (graphed prefill + decode, greedy/sample/speculative)
.\scripts\run_demo.ps1 --prompt "The capital of France is" --max-new-tokens 32
.\scripts\run_demo.ps1 --prompt "Hello" --temperature 0.8 --top-p 0.9 --speculative

# OpenAI-compatible server (LM Studio-compatible port default 1234)
& C:\Users\Karthi\triton-venv\Scripts\python.exe scripts/serve_openai.py --port 1234

# Benchmarks (results/*.csv regenerated in place)
& C:\Users\Karthi\triton-venv\Scripts\python.exe benchmarks/bench_graphed_decode.py
& C:\Users\Karthi\triton-venv\Scripts\python.exe benchmarks/bench_graphed_prefill.py
& C:\Users\Karthi\triton-venv\Scripts\python.exe benchmarks/bench_speculative_decode.py
```

## What's implemented (end-to-end)

- Tokenizer (`reference/tokenizer.py`): GGUF BPE, **exact vs
  `llama-tokenize.exe`** on 13/13 diverse samples; no BOS.
- Graphed prefill (`reference/static_batched_adapter.py`, chunk graphs,
  streaming capture) + graphed decode (`reference/static_decode_adapter.py`,
  static KV/conv buffers, logits in-graph): **~25 ms/token decode**,
  **~145 tok/s prefill** (in-session, throttle-dependent numbers).
- N-gram speculative decoding, greedy-exact and proper sampled
  (rejection sampling): ~2× in warm-history bench.
- Sampling suite (temp/top-k/top-p/min-p/repetition penalty), demo CLI,
  OpenAI-compatible server (completions/chat/streaming, serial).
- Kernels in `kernels/`: static + capturable + grouped(wide) Q8 GEMMs,
  fused QKV, decode/prefill attention (window-skip), fused cross+gate
  (split + mixed), norm-apply fusion. CUTLASS verdict: stay on Triton
  (no sm_120 BF16 builders upstream; pilot archived in
  `benchmarks/cuda_pilot/`).

## Remaining work (priority order)

1. **Fuse adapter projections** into one stacked GEMM per visit
   (~4–5% decode; cuBLAS GEMVs are ~21% of graphed token time).
2. **Fuse MoE activation chain** into grouped GEMM epilogue (~1–2%).
3. **Server hardening** (only if wanted): concurrency beyond serial,
   auth/TLS for non-localhost. Launcher: set `TRITON_CACHE_DIR` to K:
   automatically when C: free < 5 GB.
4. **Small-VRAM fallback**: auto-degrade graphed→eager when <32 GB card
   (currently OOMs instead).
5. **Long-context**: sliding-ring KV + bf16 storage implemented and
   tested to 2100 positions (window-skip must be disabled for ring
   reads — fixed). 32768 needs ~31 GB peak (borderline on this desktop);
   8192/16384 are the practical server settings today.
6. **Optional/deferred:** BF16 bit-exactness (analysis done, rejected),
   persistent monolithic kernel (decided against), CUTLASS revisit if
   upstream ships sm_120 BF16, learned drafter for speculation.

## First commands on resume

```powershell
cd C:\Users\Karthi\recurrent_depth_gpu_kernels
git status --short --branch        # expect clean, in sync at 42de581+
opencode --session ses_da2f06fafffe4JE8QpLok4JrZ4
```
