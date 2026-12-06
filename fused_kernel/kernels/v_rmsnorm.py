"""
vrmsnorm.py

Per-head RMSNorm for the value tensor used by Inkling 2 Mini.

Expected input shape:

    V: [num_tokens, num_key_value_heads, head_dimension]

Inkling 2 Mini text-attention dimensions:

    num_key_value_heads = 8
    head_dimension = 128

For every token and KV head:

    inverse_rms = rsqrt(mean(V ** 2) + epsilon)
    output = V * inverse_rms * weight

The reduction and scaling are performed in FP32. The result is stored
using the input tensor's dtype.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

INKLING_NUM_KEY_VALUE_HEADS = 8
INKLING_HEAD_DIMENSION = 128


@triton.jit
def _v_rmsnorm_kernel(
        input_ptr,
        weight_ptr,
        output_ptr,
        num_vectors,
        stride_input_vector,
        stride_input_dimension,
        stride_output_vector,
        stride_output_dimension,
        epsilon: tl.constexpr,
        HEAD_DIMENSION: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        USE_WEIGHT: tl.constexpr,
):
    """
    One Triton program processes one value-head vector.

    The wrapper presents the input as:

        [num_tokens * num_kv_heads, head_dimension]
    """

    vector_index = tl.program_id(axis=0)

    if vector_index >= num_vectors:
        return

    dimension_offsets = tl.arange(0, BLOCK_SIZE)
    dimension_mask = dimension_offsets < HEAD_DIMENSION

    input_addresses = (
            input_ptr
            + vector_index * stride_input_vector
            + dimension_offsets * stride_input_dimension
    )

    values = tl.load(
        input_addresses,
        mask=dimension_mask,
        other=0.0,
    ).to(tl.float32)

    sum_of_squares = tl.sum(
        values * values,
        axis=0,
    )

    mean_square = sum_of_squares / HEAD_DIMENSION

    inverse_rms = tl.rsqrt(
        mean_square + epsilon
    )

    normalised_values = values * inverse_rms

    if USE_WEIGHT:
        weight = tl.load(
            weight_ptr + dimension_offsets,
            mask=dimension_mask,
            other=0.0,
        ).to(tl.float32)

        normalised_values *= weight

    output_addresses = (
            output_ptr
            + vector_index * stride_output_vector
            + dimension_offsets * stride_output_dimension
    )

    tl.store(
        output_addresses,
        normalised_values,
        mask=dimension_mask,
    )


def v_rmsnorm(
        value: torch.Tensor,
        weight: torch.Tensor | None = None,
        epsilon: float = 1e-6,
) -> torch.Tensor:
    """
    Apply independent RMSNorm to every value-head vector.

    Parameters
    ----------
    value:
        Value tensor with shape:

            [num_tokens, num_kv_heads, head_dimension]

        Expected Inkling 2 Mini shape:

            [num_tokens, 8, 128]

    weight:
        Optional learned RMSNorm scale with shape:

            [head_dimension]

        For Inkling 2 Mini:

            [128]

        Pass None for weight-free RMS normalisation.

    epsilon:
        Numerical stability value.

    Returns
    -------
    torch.Tensor
        Normalised value tensor with the same shape and dtype as value.
    """

    if not value.is_cuda:
        raise ValueError(
            "value must be on a CUDA device"
        )

    if value.ndim != 3:
        raise ValueError(
            "value must have shape "
            "[num_tokens, num_kv_heads, head_dimension]"
        )

    if value.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
    ):
        raise TypeError(
            "value must use FP16, BF16 or FP32"
        )

    if epsilon <= 0.0:
        raise ValueError(
            "epsilon must be greater than zero"
        )

    num_tokens, num_kv_heads, head_dimension = value.shape

    if head_dimension <= 0:
        raise ValueError(
            "head_dimension must be greater than zero"
        )

    use_weight = weight is not None

    if use_weight:
        if not weight.is_cuda:
            raise ValueError(
                "weight must be on a CUDA device"
            )

        if weight.device != value.device:
            raise ValueError(
                "weight and value must be on the same device"
            )

        if weight.ndim != 1:
            raise ValueError(
                "weight must have shape [head_dimension]"
            )

        if weight.shape[0] != head_dimension:
            raise ValueError(
                "weight length must match head_dimension"
            )

        if weight.dtype not in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
        ):
            raise TypeError(
                "weight must use FP16, BF16 or FP32"
            )

        contiguous_weight = weight.contiguous()
    else:
        # Triton still requires a valid pointer argument even when
        # USE_WEIGHT is false. This one-element tensor is never loaded.
        contiguous_weight = torch.empty(
            1,
            device=value.device,
            dtype=value.dtype,
        )

    contiguous_value = value.contiguous()

    flattened_value = contiguous_value.view(
        num_tokens * num_kv_heads,
        head_dimension,
    )

    output = torch.empty_like(flattened_value)

    block_size = triton.next_power_of_2(
        head_dimension
    )

    if block_size <= 128:
        num_warps = 4
    elif block_size <= 256:
        num_warps = 4
    else:
        num_warps = 8

    grid = (flattened_value.shape[0],)

    _v_rmsnorm_kernel[grid](
    flattened_value,
    contiguous_weight,
    output,
    flattened_value.shape[0],
    flattened_value.stride(0),
    flattened_value.stride(1),
    output.stride(0),
    output.stride(1),
    epsilon = epsilon,
    HEAD_DIMENSION = head_dimension,
    BLOCK_SIZE = block_size,
    USE_WEIGHT = use_weight,
    num_warps = num_warps,
    )
    return output.view(
    num_tokens,
    num_kv_heads,
    head_dimension,
    )


def v_rmsnorm_reference(
        value: torch.Tensor,
        weight: torch.Tensor | None = None,
        epsilon: float = 1e-6,
) -> torch.Tensor:
    """
    FP32 PyTorch reference implementation.
    """

    value_fp32 = value.float()

    inverse_rms = torch.rsqrt(
        torch.mean(
            value_fp32 * value_fp32,
            dim=-1,
            keepdim=True,
        )
        + epsilon
    )

    output = value_fp32 * inverse_rms

    if weight is not None:
        output = output * weight.float().view(
            1,
            1,
            -1,
        )

    return output.to(value.dtype)


def head_rms(
        value: torch.Tensor,
) -> torch.Tensor:
    """
    Return the RMS of each token/head vector.

    Output shape:

        [num_tokens, num_kv_heads]
    """

    value_fp32 = value.float()

    return torch.sqrt(
        torch.mean(
            value_fp32 * value_fp32,
            dim=-1,
        )
    )


def run_correctness_test(
        num_tokens: int = 128,
        dtype: torch.dtype = torch.bfloat16,
        use_weight: bool = True,
) -> None:
    """
    Compare the Triton kernel against the PyTorch reference.
    """

    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA-capable GPU is required"
        )

    torch.manual_seed(0)

    device = torch.device("cuda")

    value = torch.randn(
        (
            num_tokens,
            INKLING_NUM_KEY_VALUE_HEADS,
            INKLING_HEAD_DIMENSION,
        ),
        device=device,
        dtype=dtype,
    )

    if use_weight:
        weight = torch.randn(
            INKLING_HEAD_DIMENSION,
            device=device,
            dtype=dtype,
        )
    else:
        weight = None

    expected = v_rmsnorm_reference(
        value,
        weight,
    )

    actual = v_rmsnorm(
        value,
        weight,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=2e-2,
        atol=2e-2,
    )

    absolute_error = (
            actual.float() - expected.float()
    ).abs()

    print("Correctness test passed")
    print(f"Input shape:       {tuple(value.shape)}")
    print(f"Output shape:      {tuple(actual.shape)}")
    print(f"Learned weight:    {use_weight}")
    print(
        "Maximum error:    "
        f"{absolute_error.max().item():.6f}"
    )
    print(
        "Mean error:       "
        f"{absolute_error.mean().item():.6f}"
    )

    if weight is None:
        output_rms = head_rms(actual)

        print(
            "Maximum RMS deviation from 1: "
            f"{(output_rms - 1.0).abs().max().item():.6f}"
        )


def run_edge_case_tests() -> None:
    """
    Test zeros, constant vectors and unusually large values.
    """

    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA-capable GPU is required"
        )

    device = torch.device("cuda")

    value = torch.zeros(
        (
            3,
            1,
            INKLING_HEAD_DIMENSION,
        ),
        device=device,
        dtype=torch.float32,
    )

    # Zero vector.
    value[0, 0, :] = 0.0

    # Constant positive vector.
    value[1, 0, :] = 2.0

    # Large values, useful for detecting reduced-precision overflow.
    value[2, 0, :] = 1000.0

    expected = v_rmsnorm_reference(
        value,
        weight=None,
    )

    actual = v_rmsnorm(
        value,
        weight=None,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )

    if not torch.isfinite(actual).all():
        raise AssertionError(
            "The output contains NaN or Inf values"
        )

    print("Edge-case tests passed")


def run_benchmark(
        num_tokens: int,
        dtype: torch.dtype = torch.bfloat16,
) -> None:
    """
    Benchmark the Triton and PyTorch implementations.
    """

    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA-capable GPU is required"
        )

    device = torch.device("cuda")

    value = torch.randn(
        (
            num_tokens,
            INKLING_NUM_KEY_VALUE_HEADS,
            INKLING_HEAD_DIMENSION,
        ),
        device=device,
        dtype=dtype,
    )

    weight = torch.randn(
        INKLING_HEAD_DIMENSION,
        device=device,
        dtype=dtype,
    )

    # Compile and warm up the Triton kernel.
    v_rmsnorm(
        value,
        weight,
    )

    torch.cuda.synchronize()

    triton_latency_ms = triton.testing.do_bench(
        lambda: v_rmsnorm(
            value,
            weight,
        )
    )

    pytorch_latency_ms = triton.testing.do_bench(
        lambda: v_rmsnorm_reference(
            value,
            weight,
        )
    )

    speedup = (
            pytorch_latency_ms / triton_latency_ms
    )

    print(
        f"tokens={num_tokens:5d} | "
        f"Triton={triton_latency_ms:.4f} ms | "
        f"PyTorch={pytorch_latency_ms:.4f} ms | "
        f"speedup={speedup:.3f}x"
    )


if __name__ == "__main__":
    run_edge_case_tests()

    run_correctness_test(
        use_weight=False,
    )

    run_correctness_test(
        use_weight=True,
    )

    print()
    print("Benchmark")

    for token_count in (
            1,
            4,
            16,
            128,
            512,
            2048,
    ):
        run_benchmark(
            num_tokens=token_count,
        )