# This kernel will combine Q clipping, K clipping and V RMSNorm into one kernel

# Input:
# packed_qkv: [num_tokens, packed_width]

# Output:
# Q: [num_tokens, 24, 128]
# K: [num_tokens, 8, 128]
# V: [num_tokens, 8, 128]

# qkv_postprocess.py
# ├── _packed_qkv_postprocess_kernel() X
# ├── packed_qkv_postprocess()
# ├── packed_qkv_postprocess_reference()
# └── optional standalone correctness test
from __future__ import annotations
import math
import torch
import triton
import triton.language as tl

from fused_kernel.kernels.v_rmsnorm import head_rms

from fused_kernel.kernels.qk_clip import (
    maximum_head_norm,
    INKLING_QK_CLIP_THRESHOLD,
    l2_clip_reference,
    clip_qk,
    run_edge_case_tests,
    run_benchmark
)
from fused_kernel.kernels.qkv_projection import QKVLayout

INKLING_NUM_QUERY_HEADS = 24
INKLING_NUM_KEY_VALUE_HEADS = 8
INKLING_HEAD_DIMENSION = 128


@triton.jit
def _packed_qkv_postprocess_kernel(
    # Input
    packed_qkv_ptr,

    # Outputs
    q_output_ptr,
    k_output_ptr,
    v_output_ptr,

    # Optional learned V RMSNorm weight
    v_rms_weight_ptr,

    # Input strides
    stride_input_token: tl.constexpr,
    stride_input_column: tl.constexpr,

    # Q output strides
    stride_q_token: tl.constexpr,
    stride_q_head: tl.constexpr,
    stride_q_dimension: tl.constexpr,

    # K output strides
    stride_k_token: tl.constexpr,
    stride_k_head: tl.constexpr,
    stride_k_dimension: tl.constexpr,

    # V output strides
    stride_v_token: tl.constexpr,
    stride_v_head: tl.constexpr,
    stride_v_dimension: tl.constexpr,

    # Runtime dimensions
    num_tokens,

    # Compile-time layout
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIMENSION: tl.constexpr,
    Q_WIDTH: tl.constexpr,
    K_WIDTH: tl.constexpr,
    TOTAL_HEAD_VECTORS: tl.constexpr,

    # Numerical constants
    QK_CLIP_THRESHOLD: tl.constexpr,
    QK_CLIP_EPSILON: tl.constexpr,
    V_RMS_EPSILON: tl.constexpr,

    # Kernel configuration
    USE_V_WEIGHT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Axis 0 selects the token.
    token_index = tl.program_id(axis=0)

    # Axis 1 selects one Q, K, or V head vector.
    local_vector_index = tl.program_id(axis=1)

    dimension_offsets = tl.arange(
        0,
        BLOCK_SIZE,
    )

    dimension_mask = (
        dimension_offsets < HEAD_DIMENSION
    )

    q_boundary = NUM_QUERY_HEADS

    k_boundary = (
        NUM_QUERY_HEADS
        + NUM_KV_HEADS
    )

    is_q = (
        local_vector_index < q_boundary
    )

    is_k = (
        (local_vector_index >= q_boundary)
        & (local_vector_index < k_boundary)
    )

    # The launch grid guarantees that the remaining programs are V.
    is_v = (
        local_vector_index >= k_boundary
    )

    q_head_index = local_vector_index

    k_head_index = (
        local_vector_index
        - NUM_QUERY_HEADS
    )

    v_head_index = (
        local_vector_index
        - NUM_QUERY_HEADS
        - NUM_KV_HEADS
    )

    # Select a valid regional head index for the input load.
    head_index = tl.where(
        is_q,
        q_head_index,
        tl.where(
            is_k,
            k_head_index,
            v_head_index,
        ),
    )

    # Packed input layout: [Q | K | V].
    region_start = tl.where(
        is_q,
        0,
        tl.where(
            is_k,
            Q_WIDTH,
            Q_WIDTH + K_WIDTH,
        ),
    )

    head_column_start = (
        region_start
        + head_index * HEAD_DIMENSION
    )

    input_columns = (
        head_column_start
        + dimension_offsets
    )

    input_addresses = (
        packed_qkv_ptr
        + token_index * stride_input_token
        + input_columns * stride_input_column
    )

    # Load one complete head vector and perform reductions in FP32.
    values = tl.load(
        input_addresses,
        mask=dimension_mask,
        other=0.0,
    ).to(tl.float32)

    sum_of_squares = tl.sum(
        values * values,
        axis=0,
    )

    if is_q:
        # Q uses per-head L2 clipping.
        l2_norm = tl.sqrt(
            sum_of_squares
        )

        safe_norm = tl.maximum(
            l2_norm,
            QK_CLIP_EPSILON,
        )

        clip_scale = tl.minimum(
            1.0,
            QK_CLIP_THRESHOLD / safe_norm,
        )

        clipped_values = (
            values * clip_scale
        )

        q_output_addresses = (
            q_output_ptr
            + token_index * stride_q_token
            + q_head_index * stride_q_head
            + dimension_offsets
            * stride_q_dimension
        )

        tl.store(
            q_output_addresses,
            clipped_values,
            mask=dimension_mask,
        )

    elif is_k:
        # K uses the same per-head L2 clipping.
        l2_norm = tl.sqrt(
            sum_of_squares
        )

        safe_norm = tl.maximum(
            l2_norm,
            QK_CLIP_EPSILON,
        )

        clip_scale = tl.minimum(
            1.0,
            QK_CLIP_THRESHOLD / safe_norm,
        )

        clipped_values = (
            values * clip_scale
        )

        k_output_addresses = (
            k_output_ptr
            + token_index * stride_k_token
            + k_head_index * stride_k_head
            + dimension_offsets
            * stride_k_dimension
        )

        tl.store(
            k_output_addresses,
            clipped_values,
            mask=dimension_mask,
        )

    else:
        # V uses per-head RMSNorm.
        mean_square = (
            sum_of_squares
            / HEAD_DIMENSION
        )

        inverse_rms = tl.rsqrt(
            mean_square
            + V_RMS_EPSILON
        )

        normalised_values = (
            values * inverse_rms
        )

        if USE_V_WEIGHT:
            weight = tl.load(
                v_rms_weight_ptr
                + dimension_offsets,
                mask=dimension_mask,
                other=0.0,
            ).to(tl.float32)

            normalised_values = (
                normalised_values
                * weight
            )

        v_output_addresses = (
            v_output_ptr
            + token_index * stride_v_token
            + v_head_index * stride_v_head
            + dimension_offsets
            * stride_v_dimension
        )

        tl.store(
            v_output_addresses,
            normalised_values,
            mask=dimension_mask,
        )


def packed_qkv_postprocess(
        packed_qkv: torch.Tensor,
        layout: QKVLayout,
        v_rms_weight: torch.Tensor | None,
        qk_clip_threshold: float,
        qk_clip_epsilon: float = 1e-6,
        v_rms_epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Apply Q/K L2 clipping and V RMSNorm to packed QKV.

    Input
    -----
    packed_qkv:
        [num_tokens, packed_width]

    Returns
    -------
    q_output:
        [num_tokens, num_query_heads, head_dimension]

    k_output:
        [num_tokens, num_key_value_heads, head_dimension]

    v_output:
        [num_tokens, num_key_value_heads, head_dimension]
    """

    if not packed_qkv.is_cuda:
        raise ValueError(
            "packed_qkv must be on a CUDA device"
        )

    if packed_qkv.ndim != 2:
        raise ValueError(
            "packed_qkv must have shape "
            "[num_tokens, packed_width]"
        )

    if packed_qkv.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
    ):
        raise TypeError(
            "packed_qkv must use FP16, BF16 or FP32"
        )

    num_tokens, packed_width = packed_qkv.shape

    if num_tokens <= 0:
        raise ValueError(
            "packed_qkv must contain at least one token"
        )

    if packed_width != layout.packed_width:
        raise ValueError(
            f"Expected packed width {layout.packed_width}, "
            f"received {packed_width}"
        )

    if packed_qkv.stride(1) != 1:
        raise ValueError(
            "The packed QKV dimension must be contiguous"
        )

    if qk_clip_threshold <= 0.0:
        raise ValueError(
            "qk_clip_threshold must be positive"
        )

    if qk_clip_epsilon <= 0.0:
        raise ValueError(
            "qk_clip_epsilon must be positive"
        )

    if v_rms_epsilon <= 0.0:
        raise ValueError(
            "v_rms_epsilon must be positive"
        )

    use_v_weight = v_rms_weight is not None

    if use_v_weight:
        if not v_rms_weight.is_cuda:
            raise ValueError(
                "v_rms_weight must be on a CUDA device"
            )

        if v_rms_weight.device != packed_qkv.device:
            raise ValueError(
                "v_rms_weight and packed_qkv must be "
                "on the same device"
            )

        if v_rms_weight.dtype != packed_qkv.dtype:
            raise ValueError(
                "v_rms_weight and packed_qkv must use "
                "the same dtype"
            )

        if v_rms_weight.shape != (
                layout.head_dimension,
        ):
            raise ValueError(
                "v_rms_weight must have shape "
                f"[{layout.head_dimension}]"
            )

        kernel_v_weight = v_rms_weight.contiguous()

    else:
        # Triton still requires a valid pointer argument.
        # This tensor is not loaded when USE_V_WEIGHT is false.
        kernel_v_weight = torch.empty(
            1,
            device=packed_qkv.device,
            dtype=packed_qkv.dtype,
        )

    q_output = torch.empty(
        (
            num_tokens,
            layout.num_query_heads,
            layout.head_dimension,
        ),
        device=packed_qkv.device,
        dtype=packed_qkv.dtype,
    )

    k_output = torch.empty(
        (
            num_tokens,
            layout.num_key_value_heads,
            layout.head_dimension,
        ),
        device=packed_qkv.device,
        dtype=packed_qkv.dtype,
    )

    v_output = torch.empty_like(k_output)

    total_head_vectors = (
            layout.num_query_heads
            + 2 * layout.num_key_value_heads
    )

    block_size = triton.next_power_of_2(
        layout.head_dimension
    )

    # One Triton program processes one complete Q, K, or V head.
    grid = (
        num_tokens,
        total_head_vectors,
    )

    _packed_qkv_postprocess_kernel[grid](
        # Input
    packed_qkv,

    # Outputs
    q_output,
    k_output,
    v_output,

    # Optional V RMSNorm weight
    kernel_v_weight,

    # Input strides
    packed_qkv.stride(0),
    packed_qkv.stride(1),

    # Q output strides
    q_output.stride(0),
    q_output.stride(1),
    q_output.stride(2),

    # K output strides
    k_output.stride(0),
    k_output.stride(1),
    k_output.stride(2),

    # V output strides
    v_output.stride(0),
    v_output.stride(1),
    v_output.stride(2),

    # Runtime dimensions
    num_tokens,

    # Compile-time layout
    NUM_QUERY_HEADS = layout.num_query_heads,
    NUM_KV_HEADS = layout.num_key_value_heads,
    HEAD_DIMENSION = layout.head_dimension,
    Q_WIDTH = layout.q_width,
    K_WIDTH = layout.k_width,
    TOTAL_HEAD_VECTORS = total_head_vectors,

    # Numerical constants
    QK_CLIP_THRESHOLD = qk_clip_threshold,
    QK_CLIP_EPSILON = qk_clip_epsilon,
    V_RMS_EPSILON = v_rms_epsilon,

    # Kernel configuration
    USE_V_WEIGHT = use_v_weight,
    BLOCK_SIZE = block_size,

    num_warps = 4,
    )


    return q_output, k_output, v_output




def run_correctness_test(
        num_tokens: int = 128,
        dtype: torch.dtype = torch.bfloat16,
):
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

def reference_qkv(
    packed_qkv,
    v_rms_weight=None,
    eps=1e-6,
):
    num_tokens = packed_qkv.shape[0]

    q_width = 24 * 128
    k_width = 8 * 128
    v_width = 8 * 128

    q = packed_qkv[:, :q_width].view(
        num_tokens, 24, 128
    )

    k = packed_qkv[:, q_width:q_width+k_width].view(
        num_tokens, 8, 128
    )

    v = packed_qkv[:, q_width+k_width:].view(
        num_tokens, 8, 128
    )

    q_ref = clip_qk(q)
    k_ref = clip_qk(k)

    v_ref = head_rms(v, v_rms_weight, eps)

    return q_ref, k_ref, v_ref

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