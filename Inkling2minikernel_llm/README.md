# Inkling 2 Mini — Loop-Aware GPU Kernels & Inference Engine

Custom GPU kernels and a working inference path for the three-pass
looped core of **Inkling 2 Mini** (physical layers 6–17 executed three
times per token; 48 logical visits per token). The validated baseline
kernels in the repository-root `fused_kernel/` package are preserved
unmodified.

Everything runs against the real Q8_0 GGUF checkpoint: a verified
FP32 reference port, a kernel-based loop executor with CUDA Graph
capture, resident expert weights, a graphed prefill/decode engine, a
matching BPE tokenizer, speculative decoding, and an
OpenAI-compatible local server.

## Headline performance (RTX 5090, BF16, real checkpoint)

| Path | Time | vs original baseline |
|---|---:|---:|
| Decode, original port (per-token disk reads) | 7,700 ms/token | — |
| Decode, eager port (resident experts) | ~202 ms/token | 38× |
| **Decode, graphed assembled** | **17.8 ms/token** (56 tok/s steady, `benchmarks/bench_steady.py`) | **~430× vs original GPU port** |
| Prefill, eager port (512 tok, same-session) | 14.3 tok/s (thermally depressed; 61 tok/s cold historically) | — |
| **Prefill, graphed (steady)** | **~5,160 tok/s @512 tok, ~4,880 tok/s @8192 tok** (`bench_steady.py`) | — |
| Speculative decode (opt-in `--speculative-ngram`) | 1.54× on summarization bench (draft 8) | acceptance-dependent |

Kernel highlights: static Q8 GEMV 12.2× vs grouping wrapper at T=1
(21 µs vs 263 µs); wide-tile grouped GEMM T=512 2983→1710 µs;
cross+down split 66→24 µs; fused gate 1.73× @T=1; prefill attention
3.0× @T=2048; window-skip 3.5× at S=8192 sliding. Full records:
`docs/loop_development_status.md`, `results/`.

## What's implemented

**Contract & schedule**
- Immutable loop contract: exact 48-visit mapping (logical index ≠
  execution order — coda owns logical 18–23 but executes last),
  AttnRes source rules, per-slot KV caches (never shared across passes).
- State banks: clone bank + static-buffer variant for graph capture.
- Cross-pass stream order `[Q,K,V,MOE]` verified against the
  checkpoint converter packing (`stack(q[2i], kv[2i], kv[2i+1], q[2i+1])`).

**Reference port (`reference/`)**
- FP32/BF16 model decode + batched prefill matching two independent
  oracles: the splash NumPy reference (max logit diff 3.1e-5) and a
  freshly built llama.cpp engine's greedy tokens. FP32 mode is the
  exact oracle; BF16 mode accepts documented rounding-point divergence.
- GGUF loader: F32/BF16/Q8_0 dequantization, memmap expert blocks,
  outer slices, lazy tokenizer-metadata parsing.
- BPE tokenizer (`tokenizer.py`): GPT-4o pre-tokenization
  (`pre=inkling2`), byte-level merges, whole-word fast path —
  **token-for-token exact vs `llama-tokenize.exe`** (13/13 diverse
  samples incl. unicode/emoji/code).
- Sampler (`sampling.py`): temperature, top-k, top-p, min-p,
  repetition penalty, seeded reproducibility, greedy mode.

**Kernels (`kernels/`)** — each validated against an independent
PyTorch reference:
- AttnRes read, cross-pass read, message gates (down/up, grouped
  three-gate), stream inverse-RMS + fused norm-apply, loop QKV
  projection, packed QKV postprocess.
- Fused QKV projection+postprocess (blocked GEMM epilogue v2, wins at
  every measured T).
- MoE GEMMs: grouped Q8 GEMM (with wide-tile K iteration + token-count
  dispatch), capturable static-metadata variant (graph-safe, no host
  syncs), static-shape decode GEMV (wide-tile dispatch), split-K GEMV
  (building block).
- Attention: decode kernel (online softmax, sink, relative bias, SWA)
  and tiled flash-style prefill kernel, both with window-skip.
- Fusions: cross+down (split over streams/rank slices), fused
  cross+gate mixed (one-launch Q/K/V gates), fused projections in the
  static adapters.

**Executor & engine (`loop/`, `reference/static_*`)**
- 48-visit executor with feature-flagged kernel/reference dispatch;
  per-visit and full-schedule CUDA Graphs.
- Expert residency: byte-budgeted Q8 block LRU, core/all-layer preload
  (26 GB), cached output head — eliminated per-token disk IO
  (decode 7.7 s → 0.20 s eager).
- Static adapters: preallocated KV (full-attention slots linear,
  sliding slots ring buffers capped at the 1024 window — this is what
  makes 32k contexts fit), in-place conv history, position tensor.
- `GraphedAssembledDecoder`: full schedule + final logits in one CUDA
  Graph (~22 ms/token); optional length buckets.
- `GraphedBatchedPrefill`: chunked graphed prefill with capturable
  grouped GEMM and streaming capture (pool-bounded).
- Speculative decoding (`speculative_decode.py`): n-gram drafter with
  longest-match chaining, batched verification, snapshot rollback;
  greedy-exact vs same-path sequential, plus proper rejection
  sampling for temperature > 0.
- OpenAI-compatible server (`scripts/serve_openai.py`, stdlib only):
  `/v1/models`, `/v1/completions`, `/v1/chat/completions`, SSE
  streaming, sampling params, serial single-sequence engine.
  Chat prompts are concatenated raw (checkpoint ships no template).

**Evaluated and rejected (documented, archived in `benchmarks/cuda_pilot/`)**
- Native CUDA C++ pilot: parity with Triton at T=128 compute-bound
  shapes, 0.26–0.47× at decode latency shapes → stay on Triton.
- CUTLASS: no BF16 warp-specialized builders exist for sm_120 yet
  (F8F6F4 only); legacy BF16 GEMM loses 4–10× to cuBLAS.

## Run the tests

From this directory, with the GPU venv (`C:\Users\Karthi\triton-venv`):

```powershell
& C:\Users\Karthi\triton-venv\Scripts\python.exe -m pytest -q
```

Current status: **542 passed / 25 skipped** without `INKLING_GGUF_PATH`
on GPU (RTX 5090, torch 2.15.0+cu134, Triton 3.9.0). Real-checkpoint
suites (port equivalence, graphed prefill/decode, speculative, server)
are gated by `INKLING_GGUF_PATH` and pass when set.

```powershell
$env:INKLING_GGUF_PATH = "K:\LM Studio\lmstudio-community\Inkling-2-Mini-GGUF\Inkling-2-Mini-Q8_0.gguf"
& C:\Users\Karthi\triton-venv\Scripts\python.exe -m pytest tests/test_static_decode_adapter.py tests/test_graphed_prefill.py tests/test_speculative_decode.py -q
```

## Run inference

```powershell
# One-click demo (graphed prefill + decode, greedy/sample/speculative)
.\scripts\run_demo.ps1 --prompt "The capital of France is" --max-new-tokens 32
.\scripts\run_demo.ps1 --prompt "Hello" --temperature 0.8 --top-p 0.9 --speculative

# OpenAI-compatible server (LM Studio default port)
& C:\Users\Karthi\triton-venv\Scripts\python.exe scripts/serve_openai.py --port 1234 --max-len 1024
# Base URL http://127.0.0.1:1234/v1  ·  model inkling-2-mini  ·  key: local
```

Notes: first run pays Triton JIT + ~30 s expert preload. Graphed paths
need ~32 GB VRAM (close other GPU apps). Keep ≥10 GB free on C: (or
point `TRITON_CACHE_DIR` at another drive). Sustained-load thermals
swing token times ~2× on this consumer card — same-session relative
comparisons are the reliable signal.

## Layout

```text
Inkling2minikernel_llm/
├── docs/            loop_contract.md, checkpoint_mapping.md,
│                    loop_development_status.md (canonical record)
├── loop/            contract, visit_index, state_bank, loop_executor,
│                    graph_capture
├── reference/       model_reference (FP32/BF16 port + adapter),
│                    gguf_loader, tokenizer, sampling,
│                    static_decode_adapter, static_batched_adapter,
│                    speculative_decode, *_reference kernels, query_mapping
├── kernels/         attnres/cross/gate/qkv/attention/gemm/fusion kernels
├── scripts/         demo_generate, serve_openai, run_demo.ps1,
│                    integrate_polynomial_2d, run_tests.*
├── tests/           contract, kernels, executor, port, graphed paths,
│                    tokenizer, sampling, server (env-gated)
├── benchmarks/      per-kernel + end-to-end benches (CSVs in results/)
└── results/         benchmark CSVs by topic
```

Flat top-level packages rooted here (`loop/`, `reference/`,
`kernels/`). Run Python from this directory (or put it first on
`PYTHONPATH`); pytest conftest enforces the same precedence and keeps
the preserved repo-root `fused_kernel/` baseline importable.

## Remaining / deferred

- Small-VRAM fallback (graphed path currently needs ~32 GB; eager port
  is the fallback), server concurrency hardening.
- Long-context validation at scale (needle + fill-to-200k runs).
  KV-cache quantization for full-attention slots is implemented
  behind `--kv-q8-full` (fits 200k next to preload-all experts;
  256/256 greedy agreement vs bf16 KV at 8192 depth).
- Chat template: none in checkpoint — raw completion only (clients
  such as LM Studio template upstream).
- Vision tower and DSpark drafter: out of scope.
- Resume plan for future sessions: `../NEXT_SESSION_PLAN.md`.
