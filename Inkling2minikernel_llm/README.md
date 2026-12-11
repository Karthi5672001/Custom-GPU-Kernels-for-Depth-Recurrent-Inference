# Inkling 2 Mini Loop-Aware Kernels

Self-contained development tree for the three-pass shared core of Inkling 2
Mini. The validated baseline kernels at the repository-root `fused_kernel/`
package are preserved and not modified (one benchmark-harness import typo
was fixed in `375d290`).

## Current scope

Milestones 0–20 implemented (see `docs/loop_development_status.md` for the
full record):

* immutable loop contract, exact 48-visit cache/visit mapping, and a
  state bank with pass/block transitions (plus a static-buffer variant
  for CUDA Graph capture);
* current-depth AttnRes: independent PyTorch reference + Triton kernel;
* cross-pass four-way reader: reference + fused Triton kernel, with a
  **contractual, not checkpoint-verified** query-order conversion gate
  (`reference/query_mapping.py`) — no checkpoint weights exist in this
  repo yet;
* rank-64 message gates: reference, down/up Triton kernels, composed
  single gate, and independent + grouped three-gate Q/K/V paths;
* post-gate stream inverse-RMS and the loop-aware QKV projection
  (packed `[Q|K|V]`, feeds the validated baseline postprocess);
* loop executor with feature-flagged kernel/reference dispatch,
  integration tests for one layer's attention and MoE inputs, and
  all-48-visits kernel-vs-reference agreement;
* CUDA Graph capture (per-visit and full-schedule), a fused
  cross-pass/gate-down kernel, and warm/cold-cache benchmarks.

Not yet possible without checkpoint weights: verifying raw query-tensor
ordering/orientations, and Milestone 17 final-logit/greedy agreement
against the real model.

## Run the tests

From this directory, with the GPU venv (`C:\Users\Karthi\triton-venv`):

```bash
python -m pytest -q
```

Current status: **431 passed** on GPU (RTX 5090, torch 2.15.0+cu134),
plus a validated FP32 model port (decode + batched prefill, executor
adapter) matching both the splash NumPy oracle (max logit diff 3e-5)
and a freshly built llama.cpp engine's greedy tokens/logprobs on the
real Q8_0 GGUF.
The reference/state tests also run on CPU (CUDA kernel tests skip).

This project uses flat top-level packages rooted here (`loop/`,
`reference/`, `kernels/`, `tests/`, `benchmarks/`). Run Python from this
directory (or put it first on `PYTHONPATH`); the pytest conftest enforces
the same precedence automatically when tests are launched from the
repository root, and appends the repository root so the preserved
baseline `fused_kernel` package remains importable for integration tests.

## Layout

```text
Inkling2minikernel_llm/
├── docs/
│   ├── loop_contract.md
│   ├── tensor_layouts.md
│   ├── checkpoint_mapping.md
│   └── loop_development_status.md
├── loop/
│   ├── contract.py
│   ├── state_bank.py
│   ├── visit_index.py
│   ├── loop_executor.py
│   └── graph_capture.py
├── reference/
│   ├── attnres_read_reference.py
│   ├── cross_pass_read_reference.py
│   ├── message_gate_reference.py
│   └── query_mapping.py
├── kernels/
│   ├── attnres_read.py
│   ├── cross_pass_read.py
│   ├── cross_gate_down_fusion.py
│   ├── message_gate_down.py
│   ├── message_gate_up_mix.py
│   ├── message_gate.py
│   ├── qkv_stream_inverse_rms.py
│   └── loop_qkv_projection.py
├── tests/
│   ├── test_visit_index.py
│   ├── test_state_bank.py
│   ├── test_active_source_semantics.py
│   ├── test_attnres_read.py
│   ├── test_cross_pass_read_reference.py
│   ├── test_cross_pass_read.py
│   ├── test_query_mapping.py
│   ├── test_message_gate_reference.py
│   ├── test_message_gate_down.py
│   ├── test_message_gate_up_mix.py
│   ├── test_message_gate.py
│   ├── test_qkv_stream_inverse_rms.py
│   ├── test_loop_qkv_projection.py
│   ├── test_loop_layer_integration.py
│   ├── test_loop_executor.py
│   ├── test_cross_gate_down_fusion.py
│   └── test_cuda_graph_capture.py
├── benchmarks/
│   ├── benchmark_attnres_read.py
│   ├── benchmark_cross_pass_read.py
│   ├── benchmark_message_gate.py
│   └── benchmark_loop_executor.py
└── results/
    ├── milestone0_packed_qkv_benchmark.csv
    ├── benchmark_attnres_read.csv
    ├── benchmark_cross_pass_read.csv
    ├── benchmark_message_gate.csv
    └── benchmark_loop_executor.csv
```
