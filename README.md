# Custom GPU Kernels for Depth-Recurrent Inference

Custom Triton GPU kernels for the attention-projection path of depth-recurrent Transformers.

This repository currently implements and evaluates an Inkling 2 Mini-style attention-projection pipeline with:

- Input inverse RMS calculation
- RMS-scaled packed QKV projection
- Per-head Q and K L2 clipping
- Per-head V RMSNorm
- A fused packed-QKV post-processing kernel
- Independent PyTorch references and correctness tests
- Reproducible RTX 5090 benchmarks

The current project focuses on operator-level kernel development. It does **not** yet implement complete Inkling 2 Mini inference, attention, KV-cache management, Mixture-of-Experts execution, or recurrent-loop scheduling.

## Implemented Pipeline

The current attention-projection path is:

```text
Hidden states
    ↓
Inverse RMS
    ↓
RMS-scaled packed QKV projection
    ↓
Packed QKV post-processing
    ├── Q per-head L2 clipping
    ├── K per-head L2 clipping
    └── V per-head RMSNorm
    ↓
Q, K and V
```

The packed post-processing kernel replaces the original sequence:

```text
Split packed QKV
    ↓
Q clipping kernel
K clipping kernel
V RMSNorm kernel
```

with one Triton kernel operating directly on the packed QKV tensor.

## Tensor Layout

The current implementation uses the following model layout:

| Parameter | Value |
|---|---:|
| Hidden size | 2304 |
| Query heads | 24 |
| Key/value heads | 8 |
| Head dimension | 128 |
| Q width | 3072 |
| K width | 1024 |
| V width | 1024 |
| Packed QKV width | 5120 |

Tensor shapes:

```text
hidden_states:      [num_tokens, 2304]
input_rms_weight:   [2304]
packed_qkv_weight:  [2304, 5120]
packed_qkv:         [num_tokens, 5120]

Q:                  [num_tokens, 24, 128]
K:                  [num_tokens,  8, 128]
V:                  [num_tokens,  8, 128]
```

The packed output layout is:

```text
Columns 0–3071:       Q
Columns 3072–4095:    K
Columns 4096–5119:    V
```

Reductions and matrix-multiplication accumulation use FP32 where appropriate, while output tensors retain the input datatype.

## Repository Structure

```text
fused_kernel/
├── benchmarks/
│   ├── __init__.py
│   ├── benchmark_analysis.ipynb
│   └── benchmark_attention_projection.py
│
├── kernels/
│   ├── attention_projection.py
│   ├── inverse_rms.py
│   ├── qk_clip.py
│   ├── qkv_postprocess.py
│   ├── qkv_projection.py
│   ├── v_rmsnorm.py
│   │
│   └── tests/
│       ├── conftest.py
│       ├── test_attention_projection.py
│       ├── test_inverse_rms.py
│       ├── test_qk_clip.py
│       ├── test_qkv_postprocess.py
│       ├── test_qkv_projection.py
│       └── test_v_rmsnorm.py
│
└── reference/
    └── reference_attention_projection.py
```

## Kernel Components

### `inverse_rms.py`

Computes one FP32 inverse-RMS value per token:

$$r_t = \frac{1}{\scriptstyle\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_{t,i}^2 + \epsilon}}$$

### `qkv_projection.py`

Applies RMS scaling inside the packed QKV GEMM prologue and produces:

```text
packed_qkv: [num_tokens, 5120]
```

The complete normalized hidden-state tensor is not materialized separately.

### `qk_clip.py`

Applies independent per-head L2 clipping to Q and K:

$$
\hat{x} = x \cdot \min\left(1, \frac{c}{\max(\lVert x\rVert_2,\epsilon)}\right)
$$

This implementation is retained as a validated baseline and fallback.

### `v_rmsnorm.py`

Applies RMSNorm independently to each V head:

$$
\hat{v} = v \cdot \scriptstyle\sqrt{\frac{1}{d}\sum_{i=1}^{d} v_i^2 + \epsilon}
$$

Weighted and weight-free modes are supported.

### `qkv_postprocess.py`

Processes packed QKV in one Triton launch:

- Q heads follow the L2-clipping path.
- K heads follow the L2-clipping path.
- V heads follow the RMSNorm path.

One Triton program owns one complete 128-element head vector.

### `attention_projection.py`

Integrates the full attention-projection pathway and supports two post-processing modes:

- `use_packed_postprocess=False`: Uses the separate Q/K clipping and V RMSNorm kernels.
- `use_packed_postprocess=True`: Uses the fused packed-QKV post-processing kernel.

The separate path is retained for correctness regression testing and A/B benchmarking.

## Correctness Validation

Every custom kernel is verified against an independent PyTorch reference implementation.

### Test Coverage
- **Data Types & Modes:** FP16/BF16 execution; weighted and weight-free V RMSNorm
- **Input Distributions:** Random, zero, and constant inputs; non-power-of-two token counts
- **Edge Cases & Stability:** Q/K vectors below/above clipping thresholds; packed Q/K/V region boundaries; `NaN` and `Inf` detection
- **Equivalence & Shapes:** Output shapes/dtypes; intermediate projection tensors; separate-vs-packed post-processing equivalence; final integrated Q, K, and V outputs

### Running Tests
Run the full test suite from the repository root:

```powershell
python -m pytest ./fused_kernel/kernels/tests -v
```

---

## Benchmark Results

Benchmarks were collected under the following environment and methodology:

| Setting | Value |
| :--- | :--- |
| **GPU** | NVIDIA RTX 5090 |
| **Operating System** | Windows |
| **Precision** | BF16 |
| **Warm-up Iterations** | 100 |
| **Measured Iterations** | 1,000 |
| **Independent Repeats** | 9 |
| **Reported Statistic** | Median (with Interquartile Range) |
| **Inputs** | Synthetic tensors |

**Evaluated Token Counts:** `1`, `4`, `16`, `32`, `64`, `128`, `256`, `512`


### Packed post-processing

Compared with separate Q clipping, K clipping and V RMSNorm:

| Result | Mean |
|---|---:|
| Post-processing speedup | Approximately 3.35× |
| Post-processing latency reduction | Approximately 69.48% |

### Complete attention-projection pipeline

Compared with the same Triton pipeline using separate post-processing kernels:

| Result | Mean |
|---|---:|
| Complete-pipeline speedup | Approximately 1.73× |
| Complete-pipeline latency reduction | Approximately 41.96% |

The packed post-processing kernel reduced complete-pipeline latency across all evaluated token counts.

These results apply only to the tested synthetic operator workload on the stated hardware and software environment. They are not end-to-end model inference results.

The final benchmark data and figure are available in:

```text
packed_ab_stable.csv
packed_ab_stable.png
```

## Running the Benchmark

Run the stable A/B benchmark from the repository root:

```powershell
python -m fused_kernel.benchmarks.benchmark_attention_projection `
    --tokens 1 4 16 32 64 128 256 512 `
    --warmup 100 `
    --iterations 1000 `
    --repeats 9 `
    --no-compile `
    --output packed_ab_stable.csv
```

The benchmark compares:

1. PyTorch eager reference
2. Triton pipeline with separate post-processing
3. Triton pipeline with packed post-processing
4. Individual Triton stages
5. Separate and packed post-processing in isolation

## Installation

Create and activate a Python virtual environment, then install the project dependencies:

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

Verify the installation:

```powershell
python -c "from fused_kernel.kernels.attention_projection import inkling_attention_projection; print('Import passed')"
```

The project was developed using a native Windows Triton environment. Linux and WSL2 installations may require a different Triton package.

## Current Limitations

The current implementation does not yet include:

- Complete self-attention
- Sliding-window or global attention
- Relative-position processing
- K/V short convolution
- KV-cache management
- Attention output projection
- Sparse MoE routing
- Quantised expert GEMMs
- Recurrent-loop message passing
- Recurrent state scheduling
- LM-head projection
- Token sampling
- Vision-model execution
- End-to-end Inkling 2 Mini generation
- Native NVFP4 or MXFP8 checkpoint execution

The current kernels use an Inkling-style tensor contract, but full checkpoint compatibility has not yet been established.

## Planned Work

The next stage is to investigate recurrence-aware execution for the shared middle-layer loop.

Planned tasks include:

1. Extract the exact loop-message and state-mixing contract from the reference model.
2. Build an independent PyTorch loop-message reference.
3. Implement and validate loop-message gate and state-mixing kernels.
4. Fuse loop-message mixing with next-pass inverse RMS where beneficial.
5. Develop a custom loop executor for the three visits to the shared core.
6. Evaluate CUDA Graphs for reducing repeated dispatch overhead.
7. Integrate complete attention and MoE execution incrementally.
8. Validate model-level logits and deterministic generation.

Experimental loop work will be developed on a separate feature branch until it is independently validated.

## Research Scope

The broader research question is whether the repeated computational structure of depth-recurrent models can be converted into measurable hardware-level benefits.

The work investigates:

- Kernel-launch consolidation
- Intermediate device-memory traffic
- Repeated weight and state reuse
- Register pressure and occupancy trade-offs
- Decode-versus-prefill behaviour
- Latency and energy per token
- Fusion across recurrent-pass boundaries

The goal is not only to produce individual faster kernels, but to determine when architectural parameter sharing translates into real GPU execution efficiency.

## Licence

This repository is released under the licence specified in `LICENSE`.

## Author

Karthi Sabanadesan

## Repository

*A potentially unsafe link has been removed*
