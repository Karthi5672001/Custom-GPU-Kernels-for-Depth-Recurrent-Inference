"""
benchmark_attention_projection.py

Benchmark the integrated Inkling-style attention-projection path.

Compared implementations:

1. PyTorch eager reference
2. torch.compile reference, when available
3. Integrated Triton pipeline

The Triton pipeline is also timed by stage:

    inverse RMS
    packed QKV projection
    Q/K clipping
    V RMSNorm

Run from the repository root:

    python -m fused_kernel.benchmarks.benchmark_attention_projection

Optional examples:

    python -m fused_kernel.benchmarks.benchmark_attention_projection \
        --dtype bfloat16

    python -m fused_kernel.benchmarks.benchmark_attention_projection \
        --tokens 1 4 16 128 512

    python -m fused_kernel.benchmarks.benchmark_attention_projection \
        --no-compile

Results are written to:

    attention_projection_benchmark.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from fused_kernels.kernels.attention_projection import (
    inkling_attention_projection,
)

from fused_kernels.kernels.inverse_rms import inverse_rms

from fused_kernels.kernels.qk_clip import (
    INKLING_QK_CLIP_THRESHOLD,
    clip_qk,
)

from fused_kernels.kernels.qkv_projection import (
    INKLING_2_MINI_LAYOUT,
    QKVLayout,
    fused_rms_qkv_projection,
    split_packed_qkv,
)
from fused_kernels.kernels.qkv_postprocess import (
    packed_qkv_postprocess,
)

from fused_kernels.kernels.v_rmsnorm import v_rmsnorm


DEFAULT_TOKEN_COUNTS = (
    1,
    4,
    16,
    32,
    64,
    128,
    512,
    2048,
)

DEFAULT_WARMUP_ITERATIONS = 100
DEFAULT_BENCHMARK_ITERATIONS = 1000
DEFAULT_REPEATS = 9
GPU_WARMUP_SECONDS = 5.0

DEFAULT_EPSILON = 1e-6


@dataclass
class BenchmarkInputs:
    hidden_states: torch.Tensor
    input_rms_weight: torch.Tensor
    packed_qkv_weight: torch.Tensor
    v_rms_weight: torch.Tensor


@dataclass
class BenchmarkResult:
    num_tokens: int
    dtype: str

    pytorch_eager_ms: float
    pytorch_compile_ms: float | None
    triton_total_ms: float

    inverse_rms_ms: float
    qkv_projection_ms: float
    qk_clip_ms: float
    v_rmsnorm_ms: float

    triton_sum_of_stages_ms: float
    eager_speedup: float
    compile_speedup: float | None

    qkv_tflops: float
    packed_qkv_weight_mib: float

    triton_total_q1_ms: float
    triton_total_q3_ms: float
    triton_total_iqr_ms: float

    triton_separate_ms: float
    triton_packed_ms: float
    packed_pipeline_speedup: float
    packed_pipeline_reduction_percent: float

    separate_postprocess_ms: float
    packed_postprocess_ms: float
    postprocess_speedup: float
    postprocess_reduction_percent: float

    triton_separate_iqr_ms: float
    triton_packed_iqr_ms: float



@dataclass
class TimingStatistics:
    median_ms: float
    q1_ms: float
    q3_ms: float
    iqr_ms: float
    minimum_ms: float
    maximum_ms: float


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark the integrated attention-projection pipeline."
        )
    )

    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=list(DEFAULT_TOKEN_COUNTS),
        help=(
            "Token counts to benchmark. "
            "Default: 1 4 16 32 64 128 512 2048"
        ),
    )

    parser.add_argument(
        "--dtype",
        choices=(
            "float16",
            "bfloat16",
        ),
        default="bfloat16",
        help="Input and weight datatype.",
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP_ITERATIONS,
        help="Warm-up iterations per benchmark.",
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=DEFAULT_BENCHMARK_ITERATIONS,
        help="Measured iterations per benchmark.",
    )

    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Disable the torch.compile comparison.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "attention_projection_benchmark.csv"
        ),
        help="CSV output path.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed.",
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="Independent timing repeats; the median is reported.",
    )

    return parser.parse_args()


def get_torch_dtype(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16

    if name == "bfloat16":
        return torch.bfloat16

    raise ValueError(f"Unsupported dtype: {name}")


def create_inputs(
    num_tokens: int,
    dtype: torch.dtype,
    layout: QKVLayout,
    seed: int,
) -> BenchmarkInputs:
    torch.manual_seed(seed)

    device = torch.device("cuda")

    hidden_states = torch.randn(
        (
            num_tokens,
            layout.hidden_size,
        ),
        device=device,
        dtype=dtype,
    )

    input_rms_weight = (
        1.0
        + 0.05
        * torch.randn(
            layout.hidden_size,
            device=device,
            dtype=dtype,
        )
    ).contiguous()

    packed_qkv_weight = (
        0.02
        * torch.randn(
            (
                layout.hidden_size,
                layout.packed_width,
            ),
            device=device,
            dtype=dtype,
        )
    ).contiguous()

    v_rms_weight = (
        1.0
        + 0.05
        * torch.randn(
            layout.head_dimension,
            device=device,
            dtype=dtype,
        )
    ).contiguous()

    return BenchmarkInputs(
        hidden_states=hidden_states,
        input_rms_weight=input_rms_weight,
        packed_qkv_weight=packed_qkv_weight,
        v_rms_weight=v_rms_weight,
    )


def l2_clip_reference(
    tensor: torch.Tensor,
    clip_threshold: float,
    epsilon: float,
) -> torch.Tensor:
    tensor_fp32 = tensor.float()

    l2_norm = torch.linalg.vector_norm(
        tensor_fp32,
        ord=2,
        dim=-1,
        keepdim=True,
    )

    scale = torch.clamp(
        clip_threshold
        / torch.clamp(
            l2_norm,
            min=epsilon,
        ),
        max=1.0,
    )

    return (
        tensor_fp32 * scale
    ).to(tensor.dtype)


def v_rmsnorm_reference(
    value: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    value_fp32 = value.float()

    inverse_rms_value = torch.rsqrt(
        torch.mean(
            value_fp32 * value_fp32,
            dim=-1,
            keepdim=True,
        )
        + epsilon
    )

    output = (
        value_fp32
        * inverse_rms_value
        * weight.float().view(
            1,
            1,
            -1,
        )
    )

    return output.to(value.dtype)


def attention_projection_reference(
    hidden_states: torch.Tensor,
    input_rms_weight: torch.Tensor,
    packed_qkv_weight: torch.Tensor,
    v_rms_weight: torch.Tensor,
    layout: QKVLayout,
    epsilon: float,
    qk_clip_threshold: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    Independent PyTorch reference.

    The scaled input is cast back to the deployed datatype before the
    matrix multiplication. This matches the Triton Tensor Core operand
    path more closely than a completely FP32 projection.
    """

    hidden_states_fp32 = hidden_states.float()

    inverse_rms_value = torch.rsqrt(
        torch.mean(
            hidden_states_fp32
            * hidden_states_fp32,
            dim=-1,
            keepdim=True,
        )
        + epsilon
    )

    normalised_hidden_states = (
        hidden_states_fp32
        * inverse_rms_value
        * input_rms_weight.float().view(
            1,
            -1,
        )
    ).to(hidden_states.dtype)

    packed_qkv = torch.matmul(
        normalised_hidden_states,
        packed_qkv_weight,
    )

    num_tokens = hidden_states.shape[0]

    q = packed_qkv[
        :,
        layout.q_slice,
    ].reshape(
        num_tokens,
        layout.num_query_heads,
        layout.head_dimension,
    )

    k = packed_qkv[
        :,
        layout.k_slice,
    ].reshape(
        num_tokens,
        layout.num_key_value_heads,
        layout.head_dimension,
    )

    v = packed_qkv[
        :,
        layout.v_slice,
    ].reshape(
        num_tokens,
        layout.num_key_value_heads,
        layout.head_dimension,
    )

    q = l2_clip_reference(
        q,
        clip_threshold=qk_clip_threshold,
        epsilon=epsilon,
    )

    k = l2_clip_reference(
        k,
        clip_threshold=qk_clip_threshold,
        epsilon=epsilon,
    )

    v = v_rmsnorm_reference(
        v,
        weight=v_rms_weight,
        epsilon=epsilon,
    )

    return q, k, v


def cuda_event_benchmark(
    function: Callable[[], object],
    warmup_iterations: int,
    benchmark_iterations: int,
    repeats: int,
) -> TimingStatistics:
    """Return median and dispersion of GPU execution time."""

    if warmup_iterations < 0:
        raise ValueError(
            "warmup_iterations cannot be negative"
        )

    if benchmark_iterations <= 0:
        raise ValueError(
            "benchmark_iterations must be positive"
        )

    if repeats < 3:
        raise ValueError(
            "repeats must be at least 3"
        )

    for _ in range(warmup_iterations):
        function()

    torch.cuda.synchronize()

    timings_ms: list[float] = []

    for _ in range(repeats):
        start_event = torch.cuda.Event(
            enable_timing=True
        )
        end_event = torch.cuda.Event(
            enable_timing=True
        )

        start_event.record()

        for _ in range(benchmark_iterations):
            function()

        end_event.record()
        torch.cuda.synchronize()

        timings_ms.append(
            start_event.elapsed_time(end_event)
            / benchmark_iterations
        )

    sorted_timings = sorted(timings_ms)

    q1_ms, _, q3_ms = statistics.quantiles(
        sorted_timings,
        n=4,
        method="inclusive",
    )

    median_ms = statistics.median(
        sorted_timings
    )

    return TimingStatistics(
        median_ms=median_ms,
        q1_ms=q1_ms,
        q3_ms=q3_ms,
        iqr_ms=q3_ms - q1_ms,
        minimum_ms=min(sorted_timings),
        maximum_ms=max(sorted_timings),
    )


def compile_reference(
    reference_function: Callable[..., object],
) -> Callable[..., object] | None:
    """
    Attempt to compile the PyTorch reference.

    torch.compile support depends on the installed PyTorch, Python,
    operating system and compiler stack. Failure does not invalidate
    the eager or Triton benchmarks.
    """

    try:
        compiled = torch.compile(
            reference_function,
            fullgraph=True,
            dynamic=False,
        )

        return compiled

    except Exception as error:
        print()
        print(
            "torch.compile setup failed; "
            "compiled comparison will be skipped."
        )
        print(
            f"Reason: {type(error).__name__}: {error}"
        )

        return None


def calculate_qkv_tflops(
    num_tokens: int,
    layout: QKVLayout,
    latency_ms: float,
) -> float:
    if latency_ms <= 0.0:
        return math.nan

    flops = (
        2
        * num_tokens
        * layout.hidden_size
        * layout.packed_width
    )

    latency_seconds = latency_ms * 1e-3

    return (
        flops
        / latency_seconds
        / 1e12
    )


def tensor_size_mib(
    tensor: torch.Tensor,
) -> float:
    total_bytes = (
        tensor.numel()
        * tensor.element_size()
    )

    return total_bytes / (1024.0 ** 2)

def build_stage_functions(
    inputs: BenchmarkInputs,
    layout: QKVLayout,
    epsilon: float,
    qk_clip_threshold: float,
) -> tuple[Callable[[], object], ...]:
    """
    Build stage benchmarks using precomputed inputs where required.

    This prevents an upstream stage from being included accidentally
    in the timing of a downstream stage.
    """

    inverse_rms_values = inverse_rms(
        inputs.hidden_states,
        epsilon=epsilon,
    )

    packed_qkv = fused_rms_qkv_projection(
        inputs.hidden_states,
        inverse_rms_values,
        inputs.input_rms_weight,
        inputs.packed_qkv_weight,
    )

    q, k, v = split_packed_qkv(
        packed_qkv,
        layout,
    )

    torch.cuda.synchronize()

    inverse_rms_stage = lambda: inverse_rms(
        inputs.hidden_states,
        epsilon=epsilon,
    )

    qkv_projection_stage = (
        lambda: fused_rms_qkv_projection(
            inputs.hidden_states,
            inverse_rms_values,
            inputs.input_rms_weight,
            inputs.packed_qkv_weight,
        )
    )

    qk_clip_stage = lambda: clip_qk(
        q,
        k,
        clip_threshold=qk_clip_threshold,
        epsilon=epsilon,
    )

    v_rmsnorm_stage = lambda: v_rmsnorm(
        v,
        weight=inputs.v_rms_weight,
        epsilon=epsilon,
    )

    def separate_postprocess_stage():
        clipped_q, clipped_k = clip_qk(
            q,
            k,
            clip_threshold=qk_clip_threshold,
            epsilon=epsilon,
        )

        normalised_v = v_rmsnorm(
            v,
            weight=inputs.v_rms_weight,
            epsilon=epsilon,
        )

        return clipped_q, clipped_k, normalised_v

    def packed_postprocess_stage():
        return packed_qkv_postprocess(
            packed_qkv=packed_qkv,
            layout=layout,
            v_rms_weight=inputs.v_rms_weight,
            qk_clip_threshold=qk_clip_threshold,
            qk_clip_epsilon=epsilon,
            v_rms_epsilon=epsilon,
        )

    return (
        inverse_rms_stage,
        qkv_projection_stage,
        qk_clip_stage,
        v_rmsnorm_stage,
        separate_postprocess_stage,
        packed_postprocess_stage,
    )




def display_result(
    result: BenchmarkResult,
) -> None:
    compile_text = (
        f"{result.pytorch_compile_ms:.4f} ms"
        if result.pytorch_compile_ms is not None
        else "not available"
    )

    compile_speedup_text = (
        f"{result.compile_speedup:.3f}x"
        if result.compile_speedup is not None
        else "not available"
    )

    print()
    print(
        f"Tokens: {result.num_tokens} | "
        f"dtype: {result.dtype}"
    )

    print(
        f"  PyTorch eager:        "
        f"{result.pytorch_eager_ms:.4f} ms"
    )

    print(
        f"  torch.compile:        "
        f"{compile_text}"
    )

    print(
        f"  Triton total:         "
        f"{result.triton_total_ms:.4f} ms "
        f"(IQR {result.triton_total_iqr_ms:.4f} ms)"
    )

    relative_iqr = (
            100.0
            * result.triton_total_iqr_ms
            / result.triton_total_ms
    )

    print(
        f"  Triton relative IQR:  "
        f"{relative_iqr:.2f}%"
    )

    print(
        f"  Sum of stage times:   "
        f"{result.triton_sum_of_stages_ms:.4f} ms"
    )

    print(
        f"  Inverse RMS:          "
        f"{result.inverse_rms_ms:.4f} ms"
    )

    print(
        f"  QKV projection:       "
        f"{result.qkv_projection_ms:.4f} ms"
    )

    print(
        f"  Q/K clipping:         "
        f"{result.qk_clip_ms:.4f} ms"
    )

    print(
        f"  V RMSNorm:            "
        f"{result.v_rmsnorm_ms:.4f} ms"
    )

    print(
        f"  Triton/eager speedup: "
        f"{result.eager_speedup:.3f}x"
    )

    print(
        f"  Triton/compile ratio: "
        f"{compile_speedup_text}"
    )

    print(
        f"  QKV throughput:       "
        f"{result.qkv_tflops:.2f} TFLOP/s"
    )

    print(
        f"  Packed weight size:   "
        f"{result.packed_qkv_weight_mib:.2f} MiB"
    )
    print(
        f"  Triton separate:      "
        f"{result.triton_separate_ms:.4f} ms "
        f"(IQR {result.triton_separate_iqr_ms:.4f} ms)"
    )

    print(
        f"  Triton packed:        "
        f"{result.triton_packed_ms:.4f} ms "
        f"(IQR {result.triton_packed_iqr_ms:.4f} ms)"
    )

    print(
        f"  Pipeline speedup:     "
        f"{result.packed_pipeline_speedup:.3f}x"
    )

    print(
        f"  Pipeline reduction:   "
        f"{result.packed_pipeline_reduction_percent:.2f}%"
    )

    print(
        f"  Separate postprocess: "
        f"{result.separate_postprocess_ms:.4f} ms"
    )

    print(
        f"  Packed postprocess:   "
        f"{result.packed_postprocess_ms:.4f} ms"
    )

    print(
        f"  Postprocess speedup:  "
        f"{result.postprocess_speedup:.3f}x"
    )

    print(
        f"  Postprocess reduction:"
        f" {result.postprocess_reduction_percent:.2f}%"
    )

def benchmark_one_shape(
    num_tokens: int,
    dtype: torch.dtype,
    layout: QKVLayout,
    warmup_iterations: int,
    benchmark_iterations: int,
    repeats: int,
    use_compile: bool,
    compiled_reference: Callable[..., object] | None,
    seed: int,
) -> BenchmarkResult:
    inputs = create_inputs(
        num_tokens=num_tokens,
        dtype=dtype,
        layout=layout,
        seed=seed,
    )

    eager_function = lambda: attention_projection_reference(
        hidden_states=inputs.hidden_states,
        input_rms_weight=inputs.input_rms_weight,
        packed_qkv_weight=inputs.packed_qkv_weight,
        v_rms_weight=inputs.v_rms_weight,
        layout=layout,
        epsilon=DEFAULT_EPSILON,
        qk_clip_threshold=INKLING_QK_CLIP_THRESHOLD,
    )

    triton_separate_function = lambda: inkling_attention_projection(
        hidden_states=inputs.hidden_states,
        input_rms_weight=inputs.input_rms_weight,
        packed_qkv_weight=inputs.packed_qkv_weight,
        v_rms_weight=inputs.v_rms_weight,
        layout=layout,
        input_rms_epsilon=DEFAULT_EPSILON,
        qk_clip_threshold=INKLING_QK_CLIP_THRESHOLD,
        qk_clip_epsilon=DEFAULT_EPSILON,
        v_rms_epsilon=DEFAULT_EPSILON,
        use_packed_postprocess=False,
        return_intermediates=False,
    )

    triton_packed_function = lambda: inkling_attention_projection(
        hidden_states=inputs.hidden_states,
        input_rms_weight=inputs.input_rms_weight,
        packed_qkv_weight=inputs.packed_qkv_weight,
        v_rms_weight=inputs.v_rms_weight,
        layout=layout,
        input_rms_epsilon=DEFAULT_EPSILON,
        qk_clip_threshold=INKLING_QK_CLIP_THRESHOLD,
        qk_clip_epsilon=DEFAULT_EPSILON,
        v_rms_epsilon=DEFAULT_EPSILON,
        use_packed_postprocess=True,
        return_intermediates=False,
    )

    # Compile and autotune all implementations before timing.
    eager_function()
    triton_separate_function()
    triton_packed_function()
    torch.cuda.synchronize()

    pytorch_eager_timing = cuda_event_benchmark(
        eager_function,
        warmup_iterations=warmup_iterations,
        benchmark_iterations=benchmark_iterations,
        repeats=repeats,
    )

    triton_separate_timing = cuda_event_benchmark(
        triton_separate_function,
        warmup_iterations=warmup_iterations,
        benchmark_iterations=benchmark_iterations,
        repeats=repeats,
    )

    triton_packed_timing = cuda_event_benchmark(
        triton_packed_function,
        warmup_iterations=warmup_iterations,
        benchmark_iterations=benchmark_iterations,
        repeats=repeats,
    )

    pytorch_eager_ms = pytorch_eager_timing.median_ms
    triton_separate_ms = triton_separate_timing.median_ms
    triton_packed_ms = triton_packed_timing.median_ms

    pytorch_compile_ms: float | None = None

    if use_compile and compiled_reference is not None:
        compiled_function = lambda: compiled_reference(
            inputs.hidden_states,
            inputs.input_rms_weight,
            inputs.packed_qkv_weight,
            inputs.v_rms_weight,
            layout,
            DEFAULT_EPSILON,
            INKLING_QK_CLIP_THRESHOLD,
        )

        try:
            compiled_function()
            torch.cuda.synchronize()

            pytorch_compile_timing = cuda_event_benchmark(
                compiled_function,
                warmup_iterations=warmup_iterations,
                benchmark_iterations=benchmark_iterations,
                repeats=repeats,
            )

            pytorch_compile_ms = (
                pytorch_compile_timing.median_ms
            )

        except Exception as error:
            print(
                "  torch.compile benchmark skipped: "
                f"{type(error).__name__}: {error}"
            )

    (
        inverse_rms_stage,
        qkv_projection_stage,
        qk_clip_stage,
        v_rmsnorm_stage,
        separate_postprocess_stage,
        packed_postprocess_stage,
    ) = build_stage_functions(
        inputs=inputs,
        layout=layout,
        epsilon=DEFAULT_EPSILON,
        qk_clip_threshold=INKLING_QK_CLIP_THRESHOLD,
    )

    # Ensure all stage kernels are compiled before measurement.
    inverse_rms_stage()
    qkv_projection_stage()
    qk_clip_stage()
    v_rmsnorm_stage()
    separate_postprocess_stage()
    packed_postprocess_stage()
    torch.cuda.synchronize()

    inverse_rms_timing = cuda_event_benchmark(
        inverse_rms_stage,
        warmup_iterations=warmup_iterations,
        benchmark_iterations=benchmark_iterations,
        repeats=repeats,
    )

    qkv_projection_timing = cuda_event_benchmark(
        qkv_projection_stage,
        warmup_iterations=warmup_iterations,
        benchmark_iterations=benchmark_iterations,
        repeats=repeats,
    )

    qk_clip_timing = cuda_event_benchmark(
        qk_clip_stage,
        warmup_iterations=warmup_iterations,
        benchmark_iterations=benchmark_iterations,
        repeats=repeats,
    )

    v_rmsnorm_timing = cuda_event_benchmark(
        v_rmsnorm_stage,
        warmup_iterations=warmup_iterations,
        benchmark_iterations=benchmark_iterations,
        repeats=repeats,
    )

    separate_postprocess_timing = cuda_event_benchmark(
        separate_postprocess_stage,
        warmup_iterations=warmup_iterations,
        benchmark_iterations=benchmark_iterations,
        repeats=repeats,
    )

    packed_postprocess_timing = cuda_event_benchmark(
        packed_postprocess_stage,
        warmup_iterations=warmup_iterations,
        benchmark_iterations=benchmark_iterations,
        repeats=repeats,
    )

    inverse_rms_ms = inverse_rms_timing.median_ms
    qkv_projection_ms = qkv_projection_timing.median_ms
    qk_clip_ms = qk_clip_timing.median_ms
    v_rmsnorm_ms = v_rmsnorm_timing.median_ms

    separate_postprocess_ms = (
        separate_postprocess_timing.median_ms
    )

    packed_postprocess_ms = (
        packed_postprocess_timing.median_ms
    )

    triton_sum_of_stages_ms = (
        inverse_rms_ms
        + qkv_projection_ms
        + qk_clip_ms
        + v_rmsnorm_ms
    )

    packed_pipeline_speedup = (
        triton_separate_ms / triton_packed_ms
    )

    packed_pipeline_reduction_percent = (
        100.0
        * (
            triton_separate_ms
            - triton_packed_ms
        )
        / triton_separate_ms
    )

    postprocess_speedup = (
        separate_postprocess_ms
        / packed_postprocess_ms
    )

    postprocess_reduction_percent = (
        100.0
        * (
            separate_postprocess_ms
            - packed_postprocess_ms
        )
        / separate_postprocess_ms
    )

    # These preserve the meaning of the old fields:
    # triton_total_ms now represents the improved packed pipeline.
    triton_total_ms = triton_packed_ms

    eager_speedup = (
        pytorch_eager_ms / triton_packed_ms
    )

    if pytorch_compile_ms is not None:
        compile_speedup = (
            pytorch_compile_ms
            / triton_packed_ms
        )
    else:
        compile_speedup = None

    qkv_tflops = calculate_qkv_tflops(
        num_tokens=num_tokens,
        layout=layout,
        latency_ms=qkv_projection_ms,
    )

    result = BenchmarkResult(
        num_tokens=num_tokens,
        dtype=str(dtype).replace("torch.", ""),
        pytorch_eager_ms=pytorch_eager_ms,
        pytorch_compile_ms=pytorch_compile_ms,
        triton_total_ms=triton_total_ms,
        inverse_rms_ms=inverse_rms_ms,
        qkv_projection_ms=qkv_projection_ms,
        qk_clip_ms=qk_clip_ms,
        v_rmsnorm_ms=v_rmsnorm_ms,
        triton_sum_of_stages_ms=triton_sum_of_stages_ms,
        eager_speedup=eager_speedup,
        compile_speedup=compile_speedup,
        qkv_tflops=qkv_tflops,
        packed_qkv_weight_mib=tensor_size_mib(
            inputs.packed_qkv_weight
        ),
        triton_total_q1_ms=triton_packed_timing.q1_ms,
        triton_total_q3_ms=triton_packed_timing.q3_ms,
        triton_total_iqr_ms=triton_packed_timing.iqr_ms,
        triton_separate_ms=triton_separate_ms,
        triton_packed_ms=triton_packed_ms,
        packed_pipeline_speedup=packed_pipeline_speedup,
        packed_pipeline_reduction_percent=(
            packed_pipeline_reduction_percent
        ),
        separate_postprocess_ms=separate_postprocess_ms,
        packed_postprocess_ms=packed_postprocess_ms,
        postprocess_speedup=postprocess_speedup,
        postprocess_reduction_percent=(
            postprocess_reduction_percent
        ),
        triton_separate_iqr_ms=(
            triton_separate_timing.iqr_ms
        ),
        triton_packed_iqr_ms=(
            triton_packed_timing.iqr_ms
        ),
    )

    del inputs
    torch.cuda.empty_cache()

    return result


import csv
from dataclasses import asdict, fields
from pathlib import Path


def write_results_to_csv(
    results: list[BenchmarkResult],
    output_path: Path,
) -> Path:
    field_names = [f.name for f in fields(BenchmarkResult)]

    # Ensure the parent directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Find a non-conflicting filename (e.g., results.csv -> results_1.csv)
    target_path = output_path
    counter = 1
    while target_path.exists():
        target_path = output_path.with_name(
            f"{output_path.stem}_{counter}{output_path.suffix}"
        )
        counter += 1

    # Use mode="x" (exclusive creation) to guarantee no accidental overwrites
    with target_path.open(
        mode="x",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=field_names,
        )
        writer.writeheader()
        for result in results:
            writer.writerow(asdict(result))

    return target_path



def print_environment() -> None:
    print("Environment")
    print(f"  PyTorch:       {torch.__version__}")
    print(f"  CUDA runtime:  {torch.version.cuda}")
    print(
        "  GPU:           "
        f"{torch.cuda.get_device_name(0)}"
    )

    properties = torch.cuda.get_device_properties(0)

    print(
        "  GPU memory:    "
        f"{properties.total_memory / (1024 ** 3):.2f} GiB"
    )

def warm_up_gpu(
    duration_seconds: float = GPU_WARMUP_SECONDS,
) -> None:
    """
    Run repeated BF16 matrix multiplications before benchmarking.

    This moves the GPU out of its low-power idle state and helps
    stabilise clock frequencies.
    """

    matrix_size = 4096

    a = torch.randn(
        (matrix_size, matrix_size),
        device="cuda",
        dtype=torch.bfloat16,
    )

    b = torch.randn(
        (matrix_size, matrix_size),
        device="cuda",
        dtype=torch.bfloat16,
    )

    start_time = time.perf_counter()

    while (
        time.perf_counter() - start_time
        < duration_seconds
    ):
        torch.matmul(a, b)

    torch.cuda.synchronize()

    del a
    del b

    torch.cuda.empty_cache()

def main() -> None:
    arguments = parse_arguments()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA-capable GPU is required"
        )

    if arguments.warmup < 0:
        raise ValueError(
            "--warmup cannot be negative"
        )

    if arguments.iterations <= 0:
        raise ValueError(
            "--iterations must be positive"
        )

    if arguments.repeats < 3:
        raise ValueError(
            "--repeats must be at least 3"
        )

    if any(
        token_count <= 0
        for token_count in arguments.tokens
    ):
        raise ValueError(
            "All token counts must be positive"
        )

    dtype = get_torch_dtype(
        arguments.dtype
    )

    layout = INKLING_2_MINI_LAYOUT

    print_environment()

    print()
    print(
        f"Warming up GPU for "
        f"{GPU_WARMUP_SECONDS:.1f} seconds..."
    )

    warm_up_gpu()

    print("GPU warm-up complete.")

    print()
    print("Model layout")
    print(
        f"  Hidden size:   {layout.hidden_size}"
    )
    print(
        f"  Q heads:       {layout.num_query_heads}"
    )
    print(
        f"  KV heads:      {layout.num_key_value_heads}"
    )
    print(
        f"  Head dimension:{layout.head_dimension}"
    )
    print(
        f"  Packed width:  {layout.packed_width}"
    )

    compiled_reference = None

    if not arguments.no_compile:
        compiled_reference = compile_reference(
            attention_projection_reference
        )

    results: list[BenchmarkResult] = []

    for token_count in arguments.tokens:
        print()
        print(
            f"Benchmarking {token_count} tokens..."
        )

        result = benchmark_one_shape(
            num_tokens=token_count,
            dtype=dtype,
            layout=layout,
            warmup_iterations=arguments.warmup,
            benchmark_iterations=arguments.iterations,
            repeats=arguments.repeats,
            use_compile=not arguments.no_compile,
            compiled_reference=compiled_reference,
            seed=arguments.seed,
        )

        display_result(result)

        results.append(result)

    saved_path = write_results_to_csv(
        results,
        arguments.output,
    )

    print()
    print(
        f"Saved results to: "
        f"{saved_path.resolve()}"
    )


if __name__ == "__main__":
    main()