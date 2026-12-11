"""Q8_0 GEMV/GEMM kernel operating directly on quantized blocks.

Weights are the split GGUF Q8_0 form: FP16 scales ``[out, blocks]`` and
int8 quants ``[out, blocks, 32]`` (see `reference.gguf_loader.q8_matrix`).
One program computes one (token, output-block) tile: activations stay in
registers across the block loop, quants are dequantized on the fly --
the weight matrix is read once per token at Q8 traffic (34 bytes per
32 values) instead of dequantized BF16/FP32 traffic.

Decode-oriented: weights are re-read per token (from L2 when resident).
For large prefill batches a dequantized GEMM may win; this kernel is
for the token-at-a-time / small-batch path that dominates decode.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_ALLOWED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)

# 32 output rows/program: 72 programs for a 2304-out expert matrix
# (vs 18 at 128), which matters more than tile efficiency at decode
# sizes.  Large-batch prefill should prefer dequantized GEMM (this
# kernel re-reads weights per token).
_BLOCK_OUT = 32
_BLOCK_K = 32
_NUM_WARPS = 4


@triton.jit
def _q8_gemv_kernel(
    x_ptr,
    scales_ptr,
    quants_ptr,
    out_ptr,
    stride_x_row,
    stride_scale_out,
    stride_quant_out,
    stride_quant_block,
    stride_out_row,
    stride_split,
    IN_DIM: tl.constexpr,
    OUT_DIM: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    token = tl.program_id(axis=0)
    pid_out = tl.program_id(axis=1)
    pid_split = tl.program_id(axis=2)

    out_offsets = pid_out * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_offsets < OUT_DIM
    k_offsets = tl.arange(0, BLOCK_K)

    acc = tl.zeros([BLOCK_OUT], dtype=tl.float32)

    blocks_per_split = (NUM_BLOCKS + NUM_SPLITS - 1) // NUM_SPLITS
    block_start = pid_split * blocks_per_split
    block_end = tl.minimum(block_start + blocks_per_split, NUM_BLOCKS)

    for block_idx in range(block_start, block_end):
        scales = tl.load(
            scales_ptr + out_offsets * stride_scale_out + block_idx,
            mask=out_mask,
            other=0.0,
        ).to(tl.float32)
        quants = tl.load(
            quants_ptr
            + out_offsets[:, None] * stride_quant_out
            + block_idx * stride_quant_block
            + k_offsets[None, :],
            mask=out_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        x_values = tl.load(
            x_ptr + token * stride_x_row + block_idx * BLOCK_K + k_offsets,
            mask=(block_idx * BLOCK_K + k_offsets) < IN_DIM,
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(
            quants * scales[:, None] * x_values[None, :], axis=1
        )

    tl.store(
        out_ptr
        + pid_split * stride_split
        + token * stride_out_row
        + out_offsets,
        acc,
        mask=out_mask,
    )


def q8_gemv(
    x: torch.Tensor,
    scales: torch.Tensor,
    quants: torch.Tensor,
    *,
    splits: int | None = None,
) -> torch.Tensor:
    """``out = dequantize(scales, quants) @ x`` per token row.

    ``x: [T, in]`` FP16/BF16/FP32 CUDA (contiguous last dim);
    ``scales: [out, in/32]`` FP16; ``quants: [out, in/32, 32]`` int8.
    Returns FP32 ``[T, out]``.

    ``splits`` partitions the reduction (K) dimension across programs;
    ``None`` auto-selects 8 splits for T=1, 4 for T<=8, else 1 (measured
    decode-favourable; large batches should prefer dequantized GEMM).
    """
    _validate_inputs(x, scales, quants)

    num_tokens, in_dim = x.shape
    out_dim = scales.shape[0]
    num_blocks = scales.shape[1]

    if splits is None:
        splits = 8 if num_tokens == 1 else 4 if num_tokens <= 8 else 1
    if splits <= 0:
        raise ValueError(f"splits must be positive, received {splits}")
    splits = min(splits, num_blocks)

    partials = torch.empty(
        (splits, num_tokens, out_dim),
        device=x.device,
        dtype=torch.float32,
    )
    grid = (
        num_tokens,
        triton.cdiv(out_dim, _BLOCK_OUT),
        splits,
    )
    _q8_gemv_kernel[grid](
        x,
        scales,
        quants,
        partials,
        x.stride(0),
        scales.stride(0),
        quants.stride(0),
        quants.stride(1),
        partials.stride(1),
        partials.stride(0),
        IN_DIM=in_dim,
        OUT_DIM=out_dim,
        NUM_BLOCKS=num_blocks,
        NUM_SPLITS=splits,
        BLOCK_OUT=_BLOCK_OUT,
        BLOCK_K=_BLOCK_K,
        num_warps=_NUM_WARPS,
    )
    if splits == 1:
        return partials[0]
    return partials.sum(dim=0)


def _validate_inputs(x, scales, quants):
    for name, tensor in (
        ("x", x),
        ("scales", scales),
        ("quants", quants),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor")

    if x.ndim != 2:
        raise ValueError("x must have shape [num_tokens, in_dim]")
    if x.dtype not in _ALLOWED_DTYPES:
        raise TypeError(
            f"x must use FP16, BF16 or FP32, received {x.dtype}"
        )
    if x.stride(-1) != 1:
        raise ValueError("x must be contiguous along the input dimension")
    if x.shape[1] % 32 != 0:
        raise ValueError(
            f"in_dim must be divisible by 32, received {x.shape[1]}"
        )

    if scales.ndim != 2:
        raise ValueError("scales must have shape [out_dim, num_blocks]")
    if scales.dtype != torch.float16:
        raise TypeError(
            f"scales must be FP16, received {scales.dtype}"
        )
    if scales.shape[1] != x.shape[1] // 32:
        raise ValueError(
            "scales block count must equal in_dim / 32"
        )
    if scales.stride(-1) != 1:
        raise ValueError("scales must be contiguous along blocks")

    if tuple(quants.shape) != (
        scales.shape[0],
        scales.shape[1],
        32,
    ):
        raise ValueError(
            f"quants must have shape [out_dim, num_blocks, 32], "
            f"received {tuple(quants.shape)}"
        )
    if quants.dtype != torch.int8:
        raise TypeError(f"quants must be int8, received {quants.dtype}")
    if quants.stride(-1) != 1:
        raise ValueError("quants must be contiguous along the block dim")

    for name, tensor in (("scales", scales), ("quants", quants)):
        if tensor.device != x.device:
            raise ValueError(
                f"{name} and x must be on the same device"
            )


__all__ = ["q8_gemv"]
