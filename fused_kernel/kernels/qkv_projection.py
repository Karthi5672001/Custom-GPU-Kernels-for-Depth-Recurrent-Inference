"""
qkv_projection.py

Fused RMS-scaled packed-QKV projection implemented in Triton.

Operation:

    normalised_x = x * rms_weight * inverse_rms[:, None]
    packed_qkv = normalised_x @ packed_qkv_weight

The normalised hidden state is never written to global memory.

Expected Inkling 2 Mini-style dimensions:

    hidden_size = 2304
    num_query_heads = 24
    num_key_value_heads = 8
    head_dimension = 96

    q_width = 24 * 96 = 2304
    k_width = 8 * 96 = 768
    v_width = 8 * 96 = 768

    packed_qkv_width = 2304 + 768 + 768 = 3840
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class QKVLayout:
    """
    Describes the packed QKV output layout.
    """

    hidden_size: int
    num_query_heads: int
    num_key_value_heads: int
    head_dimension: int

    @property
    def q_width(self) -> int:
        return self.num_query_heads * self.head_dimension

    @property
    def k_width(self) -> int:
        return self.num_key_value_heads * self.head_dimension

    @property
    def v_width(self) -> int:
        return self.num_key_value_heads * self.head_dimension

    @property
    def packed_width(self) -> int:
        return self.q_width + self.k_width + self.v_width

    @property
    def q_slice(self) -> slice:
        return slice(0, self.q_width)

    @property
    def k_slice(self) -> slice:
        return slice(
            self.q_width,
            self.q_width + self.k_width,
        )

    @property
    def v_slice(self) -> slice:
        return slice(
            self.q_width + self.k_width,
            self.packed_width,
        )


INKLING_2_MINI_LAYOUT = QKVLayout(
    hidden_size=2304,
    num_query_heads=24,
    num_key_value_heads=8,
    head_dimension=128,
)


@triton.autotune(
    configs=[
        triton.Config(
            {
                "BLOCK_M": 16,
                "BLOCK_N": 64,
                "BLOCK_K": 32,
            },
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {
                "BLOCK_M": 32,
                "BLOCK_N": 64,
                "BLOCK_K": 32,
            },
            num_warps=4,
            num_stages=3,
        ),
        triton.Config(
            {
                "BLOCK_M": 32,
                "BLOCK_N": 128,
                "BLOCK_K": 32,
            },
            num_warps=8,
            num_stages=3,
        ),
        triton.Config(
            {
                "BLOCK_M": 64,
                "BLOCK_N": 64,
                "BLOCK_K": 32,
            },
            num_warps=4,
            num_stages=4,
        ),
        triton.Config(
            {
                "BLOCK_M": 64,
                "BLOCK_N": 128,
                "BLOCK_K": 32,
            },
            num_warps=8,
            num_stages=4,
        ),
    ],
    key=[
        "NUM_TOKENS",
        "HIDDEN_SIZE",
        "PACKED_WIDTH",
    ],
)
@triton.jit
def fused_rms_qkv_projection_kernel(
        x_ptr,
        inverse_rms_ptr,
        rms_weight_ptr,
        qkv_weight_ptr,
        output_ptr,
        NUM_TOKENS: tl.constexpr,
        HIDDEN_SIZE: tl.constexpr,
        PACKED_WIDTH: tl.constexpr,
        stride_x_row: tl.constexpr,
        stride_x_hidden: tl.constexpr,
        stride_weight_k: tl.constexpr,
        stride_weight_n: tl.constexpr,
        stride_output_row: tl.constexpr,
        stride_output_n: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
):
    """
    Calculate:

        output = (
            x
            * rms_weight
            * inverse_rms[:, None]
        ) @ qkv_weight

    One Triton program calculates one BLOCK_M x BLOCK_N output tile.
    """

    program_m = tl.program_id(axis=0)
    program_n = tl.program_id(axis=1)

    token_offsets = (
            program_m * BLOCK_M
            + tl.arange(0, BLOCK_M)
    )

    output_offsets = (
            program_n * BLOCK_N
            + tl.arange(0, BLOCK_N)
    )

    hidden_offsets = tl.arange(0, BLOCK_K)

    token_mask = token_offsets < NUM_TOKENS
    output_mask = output_offsets < PACKED_WIDTH

    # Load one inverse-RMS scalar for each token row in this tile.
    inverse_rms = tl.load(
        inverse_rms_ptr + token_offsets,
        mask=token_mask,
        other=0.0,
    ).to(tl.float32)

    # Matrix accumulator remains in FP32.
    accumulator = tl.zeros(
        (BLOCK_M, BLOCK_N),
        dtype=tl.float32,
    )

    for hidden_start in range(
            0,
            HIDDEN_SIZE,
            BLOCK_K,
    ):
        current_hidden_offsets = (
                hidden_start + hidden_offsets
        )

        hidden_mask = (
                current_hidden_offsets < HIDDEN_SIZE
        )

        # Load X tile:
        #
        # shape = [BLOCK_M, BLOCK_K]
        x_addresses = (
                x_ptr
                + token_offsets[:, None] * stride_x_row
                + current_hidden_offsets[None, :]
                * stride_x_hidden
        )

        x_tile = tl.load(
            x_addresses,
            mask=(
                    token_mask[:, None]
                    & hidden_mask[None, :]
            ),
            other=0.0,
        )

        # Load RMSNorm gamma values for this K tile.
        rms_weight = tl.load(
            rms_weight_ptr + current_hidden_offsets,
            mask=hidden_mask,
            other=0.0,
        ).to(tl.float32)

        # Apply RMSNorm scaling in the GEMM prologue.
        #
        # No normalised hidden-state tensor is written to VRAM.
        # Perform RMS scaling in FP32.
        normalised_x_fp32 = (
                x_tile.to(tl.float32)
                * rms_weight[None, :]
                * inverse_rms[:, None]
        )

        # Load packed QKV weight tile:
        #
        # shape = [BLOCK_K, BLOCK_N]
        weight_addresses = (
                qkv_weight_ptr
                + current_hidden_offsets[:, None]
                * stride_weight_k
                + output_offsets[None, :]
                * stride_weight_n
        )

        weight_tile = tl.load(
            weight_addresses,
            mask=(
                    hidden_mask[:, None]
                    & output_mask[None, :]
            ),
            other=0.0,
        )

        # tl.dot requires matching input dtypes. Cast the scaled input back
        # to the projection-weight dtype so Tensor Core execution remains
        # available for FP16/BF16 inputs.
        normalised_x = normalised_x_fp32.to(
            weight_tile.dtype
        )
        
        # Tensor Core matrix multiplication where supported.
        accumulator = tl.dot(
            normalised_x,
            weight_tile,
            accumulator,
        )

    # Store Q, K and V in one packed output tensor.
    output_addresses = (
            output_ptr
            + token_offsets[:, None] * stride_output_row
            + output_offsets[None, :] * stride_output_n
    )

    tl.store(
        output_addresses,
        accumulator,
        mask=(
                token_mask[:, None]
                & output_mask[None, :]
        ),
    )


def fused_rms_qkv_projection(
        x: torch.Tensor,
        inverse_rms: torch.Tensor,
        rms_weight: torch.Tensor,
        qkv_weight: torch.Tensor,
) -> torch.Tensor:
    """
    Run fused RMS scaling and packed QKV projection.

    Parameters
    ----------
    x:
        Hidden states with shape:

            [num_tokens, hidden_size]

        BF16 or FP16 is recommended.

    inverse_rms:
        One FP32 inverse-RMS value per token:

            [num_tokens]

    rms_weight:
        Learned RMSNorm gamma weights:

            [hidden_size]

    qkv_weight:
        Packed QKV projection weight in mathematical
        matrix-multiplication layout:

            [hidden_size, packed_qkv_width]

        This is the transpose of PyTorch Linear's usual stored
        weight layout.

    Returns
    -------
    torch.Tensor
        Packed QKV tensor:

            [num_tokens, packed_qkv_width]

        Packed in this order:

            [Q | K | V]
    """
    if not x.is_cuda:
        raise ValueError("x must be a CUDA tensor")

    if not inverse_rms.is_cuda:
        raise ValueError(
            "inverse_rms must be a CUDA tensor"
        )

    if not rms_weight.is_cuda:
        raise ValueError(
            "rms_weight must be a CUDA tensor"
        )

    if not qkv_weight.is_cuda:
        raise ValueError(
            "qkv_weight must be a CUDA tensor"
        )

    if x.ndim != 2:
        raise ValueError(
            "x must have shape "
            "[num_tokens, hidden_size]"
        )

    if inverse_rms.ndim != 1:
        raise ValueError(
            "inverse_rms must have shape [num_tokens]"
        )

    if rms_weight.ndim != 1:
        raise ValueError(
            "rms_weight must have shape [hidden_size]"
        )

    if qkv_weight.ndim != 2:
        raise ValueError(
            "qkv_weight must have shape "
            "[hidden_size, packed_qkv_width]"
        )

    num_tokens, hidden_size = x.shape
    weight_hidden_size, packed_width = (
        qkv_weight.shape
    )

    if inverse_rms.shape[0] != num_tokens:
        raise ValueError(
            "inverse_rms length must match num_tokens"
        )

    if rms_weight.shape[0] != hidden_size:
        raise ValueError(
            "rms_weight length must match hidden_size"
        )

    if weight_hidden_size != hidden_size:
        raise ValueError(
            "qkv_weight dimension 0 must match hidden_size"
        )

    if x.stride(1) != 1:
        raise ValueError(
            "The hidden dimension of x must be contiguous"
        )

    if qkv_weight.stride(1) != 1:
        raise ValueError(
            "qkv_weight must be contiguous along its "
            "packed output dimension"
        )

    output = torch.empty(
        (num_tokens, packed_width),
        device=x.device,
        dtype=x.dtype,
    )

    grid = lambda meta: (
        triton.cdiv(num_tokens, meta["BLOCK_M"]),
        triton.cdiv(packed_width, meta["BLOCK_N"]),
    )

    fused_rms_qkv_projection_kernel[grid](
    x,
    inverse_rms,
    rms_weight,
    qkv_weight,
    output,
    NUM_TOKENS = num_tokens,
    HIDDEN_SIZE = hidden_size,
    PACKED_WIDTH = packed_width,
    stride_x_row = x.stride(0),
    stride_x_hidden = x.stride(1),
    stride_weight_k = qkv_weight.stride(0),
    stride_weight_n = qkv_weight.stride(1),
    stride_output_row = output.stride(0),
    stride_output_n = output.stride(1),
    )

    return output


def qkv_projection_reference(
        x: torch.Tensor,
        inverse_rms: torch.Tensor,
        rms_weight: torch.Tensor,
        qkv_weight: torch.Tensor,
) -> torch.Tensor:
    """
    FP32 PyTorch reference implementation.

    This should be treated as the numerical authority during
    initial kernel development.
    """
    normalised_x = (
            x.float()
            * rms_weight.float()[None, :]
            * inverse_rms.float()[:, None]
    )

    output = normalised_x @ qkv_weight.float()

    return output.to(x.dtype)


def split_packed_qkv(
        packed_qkv: torch.Tensor,
        layout: QKVLayout,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Split packed QKV and reshape into attention-head layouts.

    Input:
        packed_qkv:
            [num_tokens, packed_width]

    Outputs:
        q:
            [num_tokens, num_query_heads, head_dimension]

        k:
            [num_tokens, num_key_value_heads, head_dimension]

        v:
            [num_tokens, num_key_value_heads, head_dimension]
    """
    if packed_qkv.ndim != 2:
        raise ValueError(
            "packed_qkv must have shape "
            "[num_tokens, packed_width]"
        )

    if packed_qkv.shape[1] != layout.packed_width:
        raise ValueError(
            f"Expected packed width "
            f"{layout.packed_width}, "
            f"received {packed_qkv.shape[1]}"
        )

    num_tokens = packed_qkv.shape[0]

    q = packed_qkv[:, layout.q_slice].reshape(
        num_tokens,
        layout.num_query_heads,
        layout.head_dimension,
    )

    k = packed_qkv[:, layout.k_slice].reshape(
        num_tokens,
        layout.num_key_value_heads,
        layout.head_dimension,
    )

    v = packed_qkv[:, layout.v_slice].reshape(
        num_tokens,
        layout.num_key_value_heads,
        layout.head_dimension,
    )

    return q, k, v


def create_packed_weight(
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        v_weight: torch.Tensor,
) -> torch.Tensor:
    """
    Pack separate PyTorch Linear weights into the layout expected
    by this Triton kernel.

    PyTorch Linear stores each weight as:

        [output_features, input_features]

    This kernel expects:

        [input_features, packed_output_features]

    Therefore, each weight is transposed before concatenation.
    """
    if q_weight.ndim != 2:
        raise ValueError("q_weight must be rank 2")

    if k_weight.ndim != 2:
        raise ValueError("k_weight must be rank 2")

    if v_weight.ndim != 2:
        raise ValueError("v_weight must be rank 2")

    hidden_size = q_weight.shape[1]

    if k_weight.shape[1] != hidden_size:
        raise ValueError(
            "Q and K input dimensions must match"
        )

    if v_weight.shape[1] != hidden_size:
        raise ValueError(
            "Q and V input dimensions must match"
        )

    return torch.cat(
        (
            q_weight.transpose(0, 1),
            k_weight.transpose(0, 1),
            v_weight.transpose(0, 1),
        ),
        dim=1,
    ).contiguous()


def calculate_inverse_rms_reference(
        x: torch.Tensor,
        epsilon: float = 1e-6,
) -> torch.Tensor:
    """
    Local inverse-RMS reference used by the standalone test.

    Replace this with the inverse_rms() function from your
    inverse_rms.py file during integration.
    """
    x_fp32 = x.float()

    return torch.rsqrt(
        torch.mean(
            x_fp32 * x_fp32,
            dim=-1,
        )
        + epsilon
    )


def run_correctness_test(
        num_tokens: int = 128,
        layout: QKVLayout = INKLING_2_MINI_LAYOUT,
        dtype: torch.dtype = torch.bfloat16,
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

    x = torch.randn(
        (num_tokens, layout.hidden_size),
        device=device,
        dtype=dtype,
    )

    rms_weight = torch.randn(
        layout.hidden_size,
        device=device,
        dtype=dtype,
    )

    # Create separate weights in PyTorch Linear layout.
    q_weight = torch.randn(
        (
            layout.q_width,
            layout.hidden_size,
        ),
        device=device,
        dtype=dtype,
    )

    k_weight = torch.randn(
        (
            layout.k_width,
            layout.hidden_size,
        ),
        device=device,
        dtype=dtype,
    )

    v_weight = torch.randn(
        (
            layout.v_width,
            layout.hidden_size,
        ),
        device=device,
        dtype=dtype,
    )

    qkv_weight = create_packed_weight(
        q_weight,
        k_weight,
        v_weight,
    )

    inverse_rms = calculate_inverse_rms_reference(x)

    expected = qkv_projection_reference(
        x,
        inverse_rms,
        rms_weight,
        qkv_weight,
    )

    actual = fused_rms_qkv_projection(
        x,
        inverse_rms,
        rms_weight,
        qkv_weight,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=2e-2,
        atol=2e-2,
    )

    q, k, v = split_packed_qkv(
        actual,
        layout,
    )

    maximum_error = (
            actual.float() - expected.float()
    ).abs().max().item()

    mean_error = (
            actual.float() - expected.float()
    ).abs().mean().item()

    print("Correctness test passed")
    print(f"Input shape:       {tuple(x.shape)}")
    print(f"Packed QKV shape:  {tuple(actual.shape)}")
    print(f"Q shape:           {tuple(q.shape)}")
    print(f"K shape:           {tuple(k.shape)}")
    print(f"V shape:           {tuple(v.shape)}")
    print(f"Maximum error:     {maximum_error:.6f}")
    print(f"Mean error:        {mean_error:.6f}")


def run_benchmark(
        num_tokens: int = 128,
        layout: QKVLayout = INKLING_2_MINI_LAYOUT,
        dtype: torch.dtype = torch.bfloat16,
) -> None:
    """
    Benchmark the Triton implementation against the PyTorch
    reference calculation.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA-capable GPU is required"
        )

    torch.manual_seed(0)

    device = torch.device("cuda")

    x = torch.randn(
        (num_tokens, layout.hidden_size),
        device=device,
        dtype=dtype,
    )

    rms_weight = torch.randn(
        layout.hidden_size,
        device=device,
        dtype=dtype,
    )

    qkv_weight = torch.randn(
        (
            layout.hidden_size,
            layout.packed_width,
        ),
        device=device,
        dtype=dtype,
    )

    inverse_rms = calculate_inverse_rms_reference(x)

    # Trigger Triton compilation and autotuning.
    fused_rms_qkv_projection(
        x,
        inverse_rms,
        rms_weight,
        qkv_weight,
    )

    torch.cuda.synchronize()

    triton_latency_ms = triton.testing.do_bench(
        lambda: fused_rms_qkv_projection(
            x,
            inverse_rms,
            rms_weight,
            qkv_weight,
        )
    )

    pytorch_latency_ms = triton.testing.do_bench(
        lambda: qkv_projection_reference(
            x,
            inverse_rms,
            rms_weight,
            qkv_weight,
        )
    )

    speedup = (
            pytorch_latency_ms / triton_latency_ms
    )

    # The packed projection performs approximately:
    #
    # 2 * M * N * K FLOPs
    flops = (
            2
            * num_tokens
            * layout.packed_width
            * layout.hidden_size
    )

    triton_tflops = (
            flops
            / (triton_latency_ms * 1e-3)
            / 1e12
    )

    print()
    print("Benchmark")
    print(f"Tokens:             {num_tokens}")
    print(f"Hidden size:        {layout.hidden_size}")
    print(f"Packed width:       {layout.packed_width}")
    print(
        f"Triton latency:     "
        f"{triton_latency_ms:.4f} ms"
    )
    print(
        f"PyTorch latency:    "
        f"{pytorch_latency_ms:.4f} ms"
    )
    print(f"Speedup:            {speedup:.3f}x")
    print(f"Triton throughput:  {triton_tflops:.2f} TFLOP/s")


if __name__ == "__main__":
    run_correctness_test(
        num_tokens=128,
    )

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