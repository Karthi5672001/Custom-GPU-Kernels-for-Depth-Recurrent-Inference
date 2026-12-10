# Loop Development Status

Date: 2026-12-09

## Milestone 0 — baseline preservation

* Branch created: `feature/loop-kernel`.
* Working tree before changes: clean (`main...origin/main`, no modifications).
* Existing suite collection: **189 tests collected**.
* Existing suite result (GPU venv, `C:\Users\Karthi\triton-venv`):
  **189 passed in 10.57s**. The same suite is skipped under the CPU-only
  system Python (`torch 2.12.1+cpu`).
* Stable packed-QKV benchmark **re-run** in the GPU venv
  (`Inkling2minikernel_llm/results/milestone0_packed_qkv_benchmark.csv`;
  BF16, warm-up 100, iterations 1000, repeats 9, `--no-compile`):

  | Tokens | Triton total (median ms) | IQR ms | Eager speedup |
  |---:|---:|---:|---:|
  | 1 | 0.1018 | 0.0218 | 3.83× |
  | 4 | 0.0914 | 0.0054 | 4.40× |
  | 16 | 0.0849 | 0.0081 | 4.72× |
  | 32 | 0.0830 | 0.0018 | 5.53× |
  | 64 | 0.0846 | 0.0159 | 4.25× |
  | 128 | 0.0825 | 0.0022 | 4.90× |
  | 256 | 0.0957 | 0.0107 | 3.64× |
  | 512 | 0.0840 | 0.0035 | 4.62× |

* One baseline **benchmark-harness import typo** was fixed to run the
  benchmark (`fused_kernels.*` → `fused_kernel.*` in
  `fused_kernel/benchmarks/benchmark_attention_projection.py`). No validated
  kernel file was modified.

### Environments

GPU venv (`C:\Users\Karthi\triton-venv\Scripts\python.exe`) — authoritative
for all Triton work:

| Item | Value |
|---|---|
| Python | 3.14.6 |
| PyTorch | 2.15.0+cu134 |
| Triton | 3.9.0 |
| CUDA runtime | 13.4 |
| GPU | NVIDIA GeForce RTX 5090 (31.82 GiB) |
| `TRITON_DEFAULT_FP_FUSION` | 1 |

The system Python (`torch 2.12.1+cpu`, Triton 3.8.0, no CUDA) is used only
for CPU logic checks of the pure-PyTorch references.

## Milestone 1 — loop contract

Status: implemented.

* `loop/contract.py`
* `loop/visit_index.py`

Covered:

* all confirmed dimensions;
* physical block mapping;
* zero-based pass validation;
* cache index formulae;
* 48 unique logical visits;
* inverse coordinate mapping;
* execution schedule (prelude, core passes 1–3, coda);
* visible-source counts;
* cross-pass query order Q/K/V/MoE;
* gate parameter shapes without bias;
* Q/K/V and packed widths.

## Milestone 2 — state bank

Status: implemented.

* `loop/state_bank.py`

Covered:

* v0 snapshot;
* completed B1–B4 sums;
* active block accumulation;
* block-boundary append and zeroing;
* pass reset to `[v0, B1, zero active B2]`;
* frozen previous-pass B2/B3;
* no alias between the frozen bank and current-pass tensors;
* source ordering and entrance source counts 2, 3, 3, 4 at layers 6, 11,
  12 and 17;
* validation of shapes, dtypes, wrong-block updates and wrong-block reads.

## Milestone 3 — current-depth AttnRes reference

Status: implemented.

* `reference/attnres_read_reference.py`

Implements the required FP32-reduction reference with source-order preservation
and input-dtype outputs.

## Milestone 4 — current-depth AttnRes Triton kernel

Status: implemented and validated on GPU.

* `kernels/attnres_read.py`
* `benchmarks/benchmark_attnres_read.py`

Design: one program per token; the source count is compile-time specialised
(`S ∈ {2,3,4,5}`, plus `S = 1` for prelude layer 0). Sources are streamed in
1024-wide hidden chunks twice — once for sum-of-squares/raw-dot statistics
(score = `inv_rms · (v·q) / √d`, algebraically equal to the reference form),
once for the weighted mix — so normalised sources are never materialised.
Scores/inverse-RMS live in a `[BLOCK_S]` register vector; all reductions and
the softmax are FP32; debug scores/weights are optional.

Measured vs the PyTorch reference (`T ∈ {1,4,17,128}`, `S ∈ {1..5}`):

| Dtype | Mixed max abs err | Scores max abs err | Weights max abs err |
|---|---:|---:|---:|
| FP32 | 1.19e-6 | 7.15e-7 | 2.09e-7 |
| BF16 | 7.81e-3 | 8.34e-7 | 2.09e-7 |

Compiled kernel (BF16, S=5, BLOCK_CHUNK=1024, num_warps=4): **n_spills = 0**,
n_regs = 48 (from Triton `CompiledKernel` metadata; Nsight Compute was not
run). Benchmark (warm-up 100, iterations 1000, repeats 9, median/IQR,
RTX 5090): Triton ≈ 0.019 ms flat across `T ∈ {1..512}`, `S ∈ {2..5}`
(launch/Python-bound; tensors are L2-resident across iterations), eager
reference ≈ 0.175 ms, speedup ≈ **9.0–9.7×** at every shape including the
primary decode sizes. Full table: `results/benchmark_attnres_read.csv`.

## Tests

Commands:

```text
cd Inkling2minikernel_llm
python -m pytest -q            # GPU venv
```

Result (GPU venv): **145 passed** (105 reference/state/contract + 40 kernel
tests). Under the CPU-only system Python the same run gives 57 passed /
39 skipped in `test_attnres_read.py` (CUDA kernel tests skip).

The tests also pass when launched from the repository root with:

```text
python -m pytest Inkling2minikernel_llm/tests -q
```

Largest absolute differences against an independent PyTorch expression over
`T ∈ {1, 4, 17, 128}`, `S ∈ {2, 3, 4, 5}`:

| Dtype | Normalised | Scores | Weights | Mixed |
|---|---:|---:|---:|---:|
| FP32 | 0 | 1.76e-6 | 4.17e-7 | 2.50e-6 |
| BF16 | 0 | 2.92e-6 | 5.36e-7 | 7.81e-3 |

BF16 mixed-output tolerance is `2e-2`, justified by BF16 rounding and not by
loosening the reference. The FP32 mixed tolerance is `5e-6` absolute because
the independent expression uses a different reduction order (`einsum` versus
multiply-and-sum).

## Benchmark status

* Milestone 0 stable packed-QKV benchmark: re-run in the GPU venv (see the
  Milestone 0 table above); results saved to
  `Inkling2minikernel_llm/results/milestone0_packed_qkv_benchmark.csv`.
* Milestone 4 AttnRes benchmark: run (see Milestone 4 above); results saved
  to `results/benchmark_attnres_read.csv` in this directory. Caveat: the benchmark
  reuses the same input tensors every iteration, so they stay L2-resident;
  cold-cache/DRAM latency will be higher.

## Known limitations and decisions

1. **Source-count interpretation.** At the first layer of a block the active
   sum is zero and omitted from the visible sources, matching the explicit
   pass reset to `[v0, B1]`. From the second layer of the block onward the
   active sum is visible. Entrance counts are B2: 2/3, B3: 3/4, B4: 4/5 and
   the four required core checks are 2, 3, 3, 4 at layers 6, 11, 12, 17.
   Prelude layer 0 has `S = 1` and is outside the `S ∈ {2,3,4,5}` kernel fast
   path. This is documented in `loop_contract.md`.
2. No checkpoint has been loaded; query order and gate orientations are
   contractual, not yet verified against weights.
3. The state bank stores sums in the input dtype. No FP32 master accumulation
   is performed in the reference.
4. The state bank snapshots at block boundaries. This prioritises alias safety
   over reference-path memory traffic.
5. Only the AttnRes Triton kernel exists so far. No CUDA Graph, fusion
   experiment (e.g. folding inverse-RMS into the mix sweep or a single-sweep
   variant) or model-level integration has been attempted. The kernel reads
   each source twice (statistics sweep + mix sweep); a one-sweep variant
   would need whole-vector registers or SRAM staging and must be measured
   against this validated baseline before replacing it.
6. Nsight Compute profiling (spills/occupancy/memory throughput) has not
   been run; spill status comes from Triton compiled-kernel metadata.

## Next safe action

Milestone 5: implement and test the cross-pass reader PyTorch reference
(`reference/cross_pass_read_reference.py`) with query order Q/K/V/MoE,
before writing the fused four-way Triton reader (Milestone 6).
