import torch
import triton
import triton.language as tl


@triton.jit
def inverse_rms_kernel(
        x_ptr,
        inverse_rms_ptr,
        row_stride,
        hidden_size: tl.constexpr,
        epsilon: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
):
    # One Triton program processes one token row.
    row = tl.program_id(axis=0)

    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_size

    # Load one token's hidden state.
    x = tl.load(
        x_ptr + row * row_stride + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.float32)

    # Accumulate squared values in FP32.
    sum_squares = tl.sum(x * x, axis=0)

    mean_square = sum_squares / hidden_size
    inverse_rms = tl.rsqrt(mean_square + epsilon)

    # Write one FP32 value per token.
    tl.store(inverse_rms_ptr + row, inverse_rms)


def inverse_rms(
        x: torch.Tensor,
        epsilon: float = 1e-6,
) -> torch.Tensor:
    """
    Calculate one FP32 inverse-RMS value per row.

    Input:
        x: [num_tokens, hidden_size], FP16, BF16 or FP32

    Output:
        [num_tokens], FP32
    """
    if not x.is_cuda:
        raise ValueError("x must be a CUDA tensor")

    if x.ndim != 2:
        raise ValueError("x must have shape [num_tokens, hidden_size]")

    if x.stride(1) != 1:
        raise ValueError("The hidden dimension must be contiguous")

    num_tokens, hidden_size = x.shape
    output = torch.empty(
        num_tokens,
        device=x.device,
        dtype=torch.float32,
    )

    block_size = triton.next_power_of_2(hidden_size)

    if block_size > 65536:
        raise ValueError(
            "Hidden dimension is too large for this single-row kernel"
        )

    if block_size <= 512:
        num_warps = 1
    elif block_size <= 4096:
        num_warps = 4
    else:
        num_warps = 8

    # Launch one Triton program for each input row.
    grid = (num_tokens,)

    inverse_rms_kernel[grid](
        x,
        output,
        x.stride(0),
        hidden_size = hidden_size,
        epsilon = epsilon,
        BLOCK_SIZE = block_size,
        num_warps = num_warps,
    )
    return output


def inverse_rms_reference(
        x: torch.Tensor,
        epsilon: float = 1e-6,
) -> torch.Tensor:
    x_fp32 = x.float()
    return torch.rsqrt(
        torch.mean(x_fp32 * x_fp32, dim=-1) + epsilon
    )


if __name__ == "__main__":
    torch.manual_seed(0)

    x = torch.randn(
        512,
        2304,
        device="cuda",
        dtype=torch.bfloat16,
    )

    expected = inverse_rms_reference(x)
    actual = inverse_rms(x)

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )

    print("Correctness test passed")
    print("Maximum error:", (actual - expected).abs().max().item())