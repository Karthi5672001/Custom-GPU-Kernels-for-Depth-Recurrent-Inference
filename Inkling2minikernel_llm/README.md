# Inkling 2 Mini Loop-Aware Kernels

Self-contained development tree for the three-pass shared core of Inkling 2
Mini. The validated baseline kernels at the repository-root `fused_kernel/`
package are preserved and are not modified.

## Current scope

Milestones 0–4:

* immutable loop contract;
* exact 48-visit cache/visit mapping;
* state bank with pass and block transitions;
* independent current-depth AttnRes PyTorch reference;
* Triton current-depth AttnRes kernel (`attnres_read.py`), validated
  against the reference with 0 register spills.

The next milestone is the cross-pass reader reference (Milestone 5).

## Run the tests

From this directory:

```bash
python -m pytest -q
```

The reference/state tests are pure PyTorch and run on CPU or CUDA; the
Triton kernel tests require CUDA and skip otherwise.

This project uses flat top-level packages rooted here (`loop/`, `reference/`,
`kernels/`, `tests/`, `benchmarks/`). Run Python from this directory (or put
it first on `PYTHONPATH`); the pytest conftest enforces the same precedence
automatically when tests are launched from the repository root.

## Layout

```text
Inkling2minikernel_llm/
├── docs/
├── loop/
│   ├── contract.py
│   ├── state_bank.py
│   └── visit_index.py
├── reference/
│   └── attnres_read_reference.py
├── kernels/
│   └── attnres_read.py
├── tests/
│   ├── test_visit_index.py
│   ├── test_state_bank.py
│   └── test_attnres_read.py
├── benchmarks/
│   └── benchmark_attnres_read.py
└── results/
    ├── milestone0_packed_qkv_benchmark.csv
    └── benchmark_attnres_read.csv
```

Future milestones add `loop/loop_executor.py`, further Triton kernels,
benchmark harnesses and integration tests in this layout.
