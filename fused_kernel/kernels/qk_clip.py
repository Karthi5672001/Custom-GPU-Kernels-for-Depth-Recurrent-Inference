"""
qk_clip.py

Triton implementation of per-head L2 clipping for Inkling 2 Mini
query and key tensors.

For each vector x:

    norm = sqrt(sum(x ** 2))
    scale = min(1, clip_threshold / max(norm, epsilon))
    output = x * scale

Inkling 2 Mini text-attention dimensions:

    query heads:      24
    key/value heads:   8
    head dimension:  128
    Q width:         3072
    K width:         1024
    V width:         1024
    packed width:    5120

This file expects Q and K to have already been split from the packed
QKV projection output.
"""

import math

import torch
import triton
import triton.language as tl

INKLING_NUM_QUERY_HEADS = 24
INKLING_NUM_KEY_VALUE_HEADS = 8
INKLING_HEAD_DIMENSION = 128

INKLING_QK_CLIP_THRESHOLD = 16.0 * math.sqrt(2.0)


@triton.jit
def _l2_clip_kernel(
        input_ptr,
        output_ptr,
        num_vectors,
        stride_vector,
        stride_dimension,
        clip_threshold: tl.constexpr,
        epsilon: tl.constexpr,
        HEAD_DIMENSION: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
):
    """
    Clip one head vector per Triton program.

    input and output are interpreted as:

        [num_vectors, HEAD_DIMENSION]

    The wrapper flattens token and head dimensions before launch.
    """

    vector_index = tl.program_id(axis=0)

    dimension_offsets = tl.arange(0, BLOCK_SIZE)
    dimension_mask = dimension_offsets < HEAD_DIMENSION

    input_addresses = (
            input_ptr
            + vector_index * stride_vector
            + dimension_offsets * stride_dimension
    )
    # Load one complete head vector
    values = tl.load(
        input_addresses,
        mask=dimension_mask,
        other=0.0,
    ).to(tl.float32)

    # Compute the square L2 norm
    squared_norm = tl.sum(
        values * values,
        axis=0,
    )
    # Compute the L2 norm
    l2_norm = tl.sqrt(squared_norm)

    safe_norm = tl.maximum(
        l2_norm,
        epsilon,
    )

    scale = tl.minimum(
        1.0,
        clip_threshold / safe_norm,
    )

    clipped_values = values * scale

    output_addresses = (
            output_ptr
            + vector_index * HEAD_DIMENSION
            + dimension_offsets
    )

    tl.store(
        output_addresses,
        clipped_values,
        mask=dimension_mask,
    )


def l2_clip_heads(
        tensor: torch.Tensor,
        clip_threshold: float = INKLING_QK_CLIP_THRESHOLD,
        epsilon: float = 1e-6,
) -> torch.Tensor:
    """
    Apply per-token, per-head L2 clipping.

    Parameters
    ----------
    tensor:
        Tensor with shape:

            [num_tokens, num_heads, head_dimension]

        FP16, BF16 or FP32.

    clip_threshold:
        Maximum permitted L2 norm for each head vector.

    epsilon:
        Lower bound used in the denominator to avoid division by zero.

    Returns
    -------
    torch.Tensor
        Clipped tensor with the same shape and dtype as the input.
    """

    if not tensor.is_cuda:
        raise ValueError("tensor must be on a CUDA device")

    if tensor.ndim != 3:
        raise ValueError(
            "tensor must have shape "
            "[num_tokens, num_heads, head_dimension]"
        )

    if tensor.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
    ):
        raise TypeError(
            "tensor must use FP16, BF16 or FP32"
        )

    if clip_threshold <= 0.0:
        raise ValueError(
            "clip_threshold must be greater than zero"
        )

    if epsilon <= 0.0:
        raise ValueError(
            "epsilon must be greater than zero"
        )

    num_tokens, num_heads, head_dimension = tensor.shape

    if head_dimension <= 0:
        raise ValueError(
            "head_dimension must be greater than zero"
        )

    # Contiguous storage makes every head vector one contiguous row.
    contiguous_tensor = tensor.contiguous()

    flattened = contiguous_tensor.view(
        num_tokens * num_heads,
        head_dimension,
    )

    output = torch.empty_like(flattened)

    block_size = triton.next_power_of_2(head_dimension)

    if block_size <= 256:
        num_warps = 4
    else:
        num_warps = 8

    grid = (flattened.shape[0],)

    _l2_clip_kernel[grid](
        flattened,
        output,
        flattened.shape[0],
        flattened.stride(0),
        flattened.stride(1),
        clip_threshold=clip_threshold,
        epsilon=epsilon,
        HEAD_DIMENSION=head_dimension,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )

    return output.view(
        num_tokens,
        num_heads,
        head_dimension,
    )


def clip_qk(
        query: torch.Tensor,
        key: torch.Tensor,
        clip_threshold: float = INKLING_QK_CLIP_THRESHOLD,
        epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Clip query and key tensors independently.

    Expected Inkling 2 Mini shapes:

        query:
            [num_tokens, 24, 128]

        key:
            [num_tokens, 8, 128]
    """

    if query.ndim != 3 or key.ndim != 3:
        raise ValueError(
            "query and key must both have shape "
            "[num_tokens, num_heads, head_dimension]"
        )

    if query.shape[0] != key.shape[0]:
        raise ValueError(
            "query and key must have the same token count"
        )

    if query.shape[2] != key.shape[2]:
        raise ValueError(
    "query and key must have the same head dimension"
    )

    if query.device != key.device:
        raise ValueError(
            "query and key must be on the same device"
        )

    if query.dtype != key.dtype:
        raise ValueError(
            "query and key must have the same dtype"
        )

    clipped_query = l2_clip_heads(
        query,
        clip_threshold=clip_threshold,
        epsilon=epsilon,
    )

    clipped_key = l2_clip_heads(
        key,
        clip_threshold=clip_threshold,
        epsilon=epsilon,
    )

    return clipped_query, clipped_key


def l2_clip_reference(
        tensor: torch.Tensor,
        clip_threshold: float = INKLING_QK_CLIP_THRESHOLD,
        epsilon: float = 1e-6,
) -> torch.Tensor:
    """
    FP32 PyTorch reference implementation.
    """

    tensor_fp32 = tensor.float()

    l2_norm = torch.linalg.vector_norm(
        tensor_fp32,
        ord=2,
        dim=-1,
        keepdim=True,
    )

    safe_norm = torch.clamp(
        l2_norm,
        min=epsilon,
    )

    scale = torch.clamp(
        clip_threshold / safe_norm,
        max=1.0,
    )

    return (
            tensor_fp32 * scale
    ).to(tensor.dtype)


def maximum_head_norm(
        tensor: torch.Tensor,
) -> float:
    """
    Return the maximum per-head L2 norm.
    """

    norms = torch.linalg.vector_norm(
        tensor.float(),
        ord=2,
        dim=-1,
    )

    return norms.max().item()


def run_correctness_test(
        num_tokens: int = 128,
        dtype: torch.dtype = torch.bfloat16,
) -> None:
    """
    Compare Triton and PyTorch implementations.
    """

    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA-capable GPU is required"
        )

    torch.manual_seed(0)

    device = torch.device("cuda")

    # Use a large standard deviation so some vectors exceed
    # Inkling's clipping threshold.
    query = torch.randn(
        (
            num_tokens,
            INKLING_NUM_QUERY_HEADS,
            INKLING_HEAD_DIMENSION,
        ),
        device=device,
        dtype=dtype,
    ) * 4.0

    key = torch.randn(
        (
            num_tokens,
            INKLING_NUM_KEY_VALUE_HEADS,
            INKLING_HEAD_DIMENSION,
        ),
        device=device,
        dtype=dtype,
    ) * 4.0

    expected_query = l2_clip_reference(query)
    expected_key = l2_clip_reference(key)

    actual_query, actual_key = clip_qk(
        query,
        key,
    )

    torch.testing.assert_close(
        actual_query,
        expected_query,
        rtol=2e-2,
        atol=2e-2,
    )

    torch.testing.assert_close(
        actual_key,
        expected_key,
        rtol=2e-2,
        atol=2e-2,
    )

    query_error = (
            actual_query.float()
            - expected_query.float()
    ).abs()

    key_error = (
            actual_key.float()
            - expected_key.float()
    ).abs()

    print("Correctness test passed")
    print()
    print(f"Q shape: {tuple(actual_query.shape)}")
    print(f"K shape: {tuple(actual_key.shape)}")
    print()
    print(
        "Input Q maximum norm:  "
        f"{maximum_head_norm(query):.6f}"
    )
    print(
        "Output Q maximum norm: "
        f"{maximum_head_norm(actual_query):.6f}"
    )
    print(
        "Input K maximum norm:  "
        f"{maximum_head_norm(key):.6f}"
    )
    print(
        "Output K maximum norm: "
        f"{maximum_head_norm(actual_key):.6f}"
    )
    print()
    print(
        "Q maximum error: "
        f"{query_error.max().item():.6f}"
    )
    print(
        "K maximum error: "
        f"{key_error.max().item():.6f}"
    )


def run_edge_case_tests() -> None:
    """
    Test zero, below-threshold and above-threshold vectors.
    """

    device = torch.device("cuda")

    threshold = INKLING_QK_CLIP_THRESHOLD

    vectors = torch.zeros(
        (3, 1, INKLING_HEAD_DIMENSION),
        device=device,
        dtype=torch.float32,
    )

    # Norm = 0: must remain zero.
    vectors[0, 0, :] = 0.0

    # Norm = threshold / 2: must remain unchanged.
    vectors[1, 0, 0] = threshold / 2.0

    # Norm = threshold * 2: must be clipped.
    vectors[2, 0, 0] = threshold * 2.0

    actual = l2_clip_heads(vectors)

    expected = l2_clip_reference(vectors)

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )

    norms = torch.linalg.vector_norm(
        actual,
        ord=2,
        dim=-1,
    ).flatten()

    torch.testing.assert_close(
        norms[0],
        torch.tensor(
            0.0,
            device=device,
        ),
    )

    torch.testing.assert_close(
        norms[1],
        torch.tensor(
            threshold / 2.0,
            device=device,
        ),
        rtol=1e-5,
        atol=1e-5,
    )

    torch.testing.assert_close(
        norms[2],
        torch.tensor(
            threshold,
            device=device,
        ),
        rtol=1e-5,
        atol=1e-5,
    )

    print("Edge-case tests passed")


def run_benchmark(
        num_tokens: int,
        dtype: torch.dtype = torch.bfloat16,
) -> None:
    """
    Benchmark Q and K clipping together.
    """

    device = torch.device("cuda")

    query = torch.randn(
        (
            num_tokens,
            INKLING_NUM_QUERY_HEADS,
            INKLING_HEAD_DIMENSION,
        ),
        device=device,
        dtype=dtype,
    )

    key = torch.randn(
        (
            num_tokens,
            INKLING_NUM_KEY_VALUE_HEADS,
            INKLING_HEAD_DIMENSION,
        ),
        device=device,
        dtype=dtype,
    )

    # Compile and warm up.
    clip_qk(query, key)
    torch.cuda.synchronize()

    triton_latency_ms = triton.testing.do_bench(
        lambda: clip_qk(query, key)
    )

    pytorch_latency_ms = triton.testing.do_bench(
        lambda: (
            l2_clip_reference(query),
            l2_clip_reference(key),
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
    run_correctness_test()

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
        run_benchmark(token_count)