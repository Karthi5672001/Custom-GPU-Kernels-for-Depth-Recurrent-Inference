"""Tensor-core Q8_0 output-head GEMV with split-K reduction.

``logits = dequant(scales, quants) @ x`` for a single row ``x``,
consuming the GGUF's native Q8_0 head blocks (no bf16 copy).  The
dequantized values equal the bf16 head rows exactly (the bf16 head
*is* q8-dequant -> bf16), so only the accumulation order differs
from the bf16 cuBLAS GEMV.

Kernel shape: one program per (out-block, K-split); each iteration
dequantizes ``[BLOCK_OUT, BLOCK_KB * 32]`` of the weight to bf16 and
runs a tensor-core ``tl.dot`` with ``x`` broadcast over a padded
M=16 tile (memory-bound: the 16x redundant compute is free, and the
MMA removes the FP32 FMA latency chain that made the naive
``q8_gemv`` slower than bf16 at T=1).  Partials ``[SPLITS, out]``
are reduced in fixed order by a second kernel -- no atomics
(measured nondeterministic elsewhere).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK_M = 16
# Swept on the real 200058x2304 head: (64, 8, splits=1) = 0.331 ms vs
# 0.611 ms for the bf16 cuBLAS GEMV (1.85x); more splits or wider
# blocks measured slower (partial traffic + fewer CTAs per SM).
_DEFAULT_BLOCK_OUT = 64
_DEFAULT_BLOCK_KB = 8
_DEFAULT_SPLITS = 1
_NUM_WARPS = 4


@triton.jit
def _q8_head_kernel(
    x_ptr,
    scales_ptr,
    quants_ptr,
    part_ptr,
    OUT_DIM: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_KB: tl.constexpr,
):
    pid_o = tl.program_id(axis=0)
    pid_s = tl.program_id(axis=1)

    out_offsets = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_offsets < OUT_DIM

    iters = tl.cdiv(NUM_BLOCKS, BLOCK_KB)
    iters_per_split = tl.cdiv(iters, SPLITS)
    it_start = pid_s * iters_per_split
    it_end = tl.minimum(it_start + iters_per_split, iters)

    m_offsets = tl.arange(0, 16)
    k_inner = tl.arange(0, 32)
    kb_offsets = tl.arange(0, BLOCK_KB)

    acc = tl.zeros([16, BLOCK_OUT], dtype=tl.float32)
    for it in range(it_start, it_end):
        kb = it * BLOCK_KB + kb_offsets
        kb_mask = kb < NUM_BLOCKS
        scales = tl.load(
            scales_ptr
            + out_offsets[:, None] * NUM_BLOCKS
            + kb[None, :],
            mask=out_mask[:, None] & kb_mask[None, :],
            other=0.0,
        ).to(tl.float32)  # [BLOCK_OUT, BLOCK_KB]
        q3 = tl.load(
            quants_ptr
            + out_offsets[:, None, None] * (NUM_BLOCKS * 32)
            + kb[None, :, None] * 32
            + k_inner[None, None, :],
            mask=out_mask[:, None, None] & kb_mask[None, :, None],
            other=0,
        )  # [BLOCK_OUT, BLOCK_KB, 32]
        weight = tl.reshape(
            q3.to(tl.float32) * scales[:, :, None],
            (BLOCK_OUT, BLOCK_KB * 32),
        ).to(tl.bfloat16)  # [BLOCK_OUT, K_TILE]

        x_vals = tl.load(
            x_ptr + kb[:, None] * 32 + k_inner[None, :],
            mask=kb_mask[:, None],
            other=0.0,
        ).to(tl.float32)  # [BLOCK_KB, 32]
        x_flat = tl.reshape(
            x_vals, (BLOCK_KB * 32,)
        ).to(tl.bfloat16)  # [K_TILE]
        # Row 0 carries x; other rows are zero (only row 0 is kept).
        x_tile = tl.where(
            m_offsets[:, None] == 0, x_flat[None, :], 0.0
        )  # [16, K_TILE]
        acc = tl.dot(x_tile, tl.trans(weight), acc)

    row0 = tl.sum(
        tl.where(m_offsets[:, None] == 0, acc, 0.0), axis=0
    )  # [BLOCK_OUT]
    tl.store(part_ptr + pid_s * OUT_DIM + out_offsets, row0, mask=out_mask)


@triton.jit
def _head_reduce_kernel(
    part_ptr,
    out_ptr,
    OUT_DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(axis=0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < OUT_DIM
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for s in tl.static_range(SPLITS):
        acc += tl.load(
            part_ptr + s * OUT_DIM + offsets, mask=mask, other=0.0
        )
    tl.store(out_ptr + offsets, acc, mask=mask)


def q8_head_gemv(
    x: torch.Tensor,
    scales: torch.Tensor,
    quants: torch.Tensor,
    *,
    splits: int = _DEFAULT_SPLITS,
    block_out: int = _DEFAULT_BLOCK_OUT,
    block_kb: int = _DEFAULT_BLOCK_KB,
) -> torch.Tensor:
    """``out = dequant(scales, quants) @ x`` for one row.

    ``x``: ``[in]`` or ``[1, in]`` FP32/BF16/FP16 CUDA; ``scales``:
    ``[out, in/32]`` FP16; ``quants``: ``[out, in/32, 32]`` int8.
    Returns FP32 ``[out]`` (softcap epilogue applied by the caller).
    """
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        raise ValueError("x must be a CUDA tensor")
    if x.ndim == 2 and x.shape[0] == 1:
        x = x[0]
    if x.ndim != 1:
        raise ValueError("x must have shape [in] or [1, in]")
    in_dim = x.shape[0]
    if in_dim % 32 != 0:
        raise ValueError("in_dim must be divisible by 32")
    if scales.ndim != 2 or scales.dtype != torch.float16:
        raise ValueError("scales must be FP16 [out, in/32]")
    if scales.shape[1] != in_dim // 32:
        raise ValueError("scales block count must equal in_dim / 32")
    if tuple(quants.shape) != (scales.shape[0], scales.shape[1], 32):
        raise ValueError("quants must be int8 [out, in/32, 32]")
    if quants.dtype != torch.int8:
        raise ValueError("quants must be int8")
    if scales.device != x.device or quants.device != x.device:
        raise ValueError("scales/quants must be on the same device as x")
    if splits < 1:
        raise ValueError("splits must be >= 1")

    out_dim = scales.shape[0]
    num_blocks = scales.shape[1]
    partials = torch.empty(
        (splits, out_dim), device=x.device, dtype=torch.float32
    )
    _q8_head_kernel[
        (triton.cdiv(out_dim, block_out), splits)
    ](
        x,
        scales,
        quants,
        partials,
        OUT_DIM=out_dim,
        NUM_BLOCKS=num_blocks,
        SPLITS=splits,
        BLOCK_OUT=block_out,
        BLOCK_KB=block_kb,
        num_warps=_NUM_WARPS,
    )
    out = torch.empty(out_dim, device=x.device, dtype=torch.float32)
    _head_reduce_kernel[(triton.cdiv(out_dim, 1024),)](
        partials,
        out,
        OUT_DIM=out_dim,
        SPLITS=splits,
        BLOCK=1024,
        num_warps=4,
    )
    return out


__all__ = ["q8_head_gemv"]
