"""Q6_K output-head GEMV (tensor-core, split-K).

``logits = dequant(qv, s) @ x`` for one row ``x``, consuming the head's
native Q6_K blocks repacked by ``GGUFLoader.q6k_head_blocks`` into
element order: ``weight[i] = (qv[i] - 32) * s[i // 16]``.  This reads
the 6.5-bit blocks directly (~0.58 GB) instead of a bf16 copy (~0.93 GB).

Same kernel shape as ``kernels/q8_head.py``: one program per
(out-block, K-split), each iteration dequantizes a 256-value super-block
to bf16 and runs a tensor-core ``tl.dot`` with ``x`` on a padded M=16
tile.  Partials are reduced in fixed order (no atomics).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK_OUT = 64
_NUM_WARPS = 4


@triton.jit
def _q6k_head_kernel(
    x_ptr,
    qv_ptr,
    s_ptr,
    part_ptr,
    stride_qv_out,
    stride_s_out,
    OUT_DIM: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
):
    pid_o = tl.program_id(axis=0)
    pid_s = tl.program_id(axis=1)

    out_offsets = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_offsets < OUT_DIM

    iters_per_split = tl.cdiv(NUM_BLOCKS, SPLITS)
    it_start = pid_s * iters_per_split
    it_end = tl.minimum(it_start + iters_per_split, NUM_BLOCKS)

    m_offsets = tl.arange(0, 16)
    k_offsets = tl.arange(0, 256)
    group_offsets = tl.arange(0, 64)
    scale_offsets = tl.arange(0, 16)

    acc = tl.zeros([16, BLOCK_OUT], dtype=tl.float32)
    for blk in range(it_start, it_end):
        # 192 bytes per super-block: 4 six-bit values in 3 bytes.
        byte_base = (
            qv_ptr + out_offsets[:, None] * stride_qv_out + blk * 192
        )
        b0 = tl.load(
            byte_base + 3 * group_offsets[None, :],
            mask=out_mask[:, None], other=0,
        ).to(tl.int32)
        b1 = tl.load(
            byte_base + 3 * group_offsets[None, :] + 1,
            mask=out_mask[:, None], other=0,
        ).to(tl.int32)
        b2 = tl.load(
            byte_base + 3 * group_offsets[None, :] + 2,
            mask=out_mask[:, None], other=0,
        ).to(tl.int32)
        s = tl.load(
            s_ptr
            + out_offsets[:, None] * stride_s_out
            + blk * 16
            + scale_offsets[None, :],
            mask=out_mask[:, None],
            other=0.0,
        )
        # Every 4 consecutive values share one 16-value scale group.
        s_exp = tl.reshape(
            tl.broadcast_to(s[:, :, None], (BLOCK_OUT, 16, 4)),
            (BLOCK_OUT, 64),
        )
        v0 = b0 & 0x3F
        v1 = ((b0 >> 6) | (b1 << 2)) & 0x3F
        v2 = ((b1 >> 4) | (b2 << 4)) & 0x3F
        v3 = b2 >> 2

        x_all = tl.load(x_ptr + blk * 256 + k_offsets).to(tl.float32)
        x_even, x_odd = tl.split(tl.reshape(x_all, (64, 2, 2)))
        x0, x2 = tl.split(x_even)
        x1, x3 = tl.split(x_odd)

        weight = ((v0.to(tl.float32) - 32.0) * s_exp).to(tl.bfloat16)
        x_tile = tl.where(
            m_offsets[:, None] == 0, x0[None, :].to(tl.bfloat16), 0.0
        )
        acc = tl.dot(x_tile, tl.trans(weight), acc)
        weight = ((v1.to(tl.float32) - 32.0) * s_exp).to(tl.bfloat16)
        x_tile = tl.where(
            m_offsets[:, None] == 0, x1[None, :].to(tl.bfloat16), 0.0
        )
        acc = tl.dot(x_tile, tl.trans(weight), acc)
        weight = ((v2.to(tl.float32) - 32.0) * s_exp).to(tl.bfloat16)
        x_tile = tl.where(
            m_offsets[:, None] == 0, x2[None, :].to(tl.bfloat16), 0.0
        )
        acc = tl.dot(x_tile, tl.trans(weight), acc)
        weight = ((v3.to(tl.float32) - 32.0) * s_exp).to(tl.bfloat16)
        x_tile = tl.where(
            m_offsets[:, None] == 0, x3[None, :].to(tl.bfloat16), 0.0
        )
        acc = tl.dot(x_tile, tl.trans(weight), acc)

    row0 = tl.sum(tl.where(m_offsets[:, None] == 0, acc, 0.0), axis=0)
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


def q6k_head_gemv(
    x: torch.Tensor,
    qv: torch.Tensor,
    s: torch.Tensor,
    *,
    splits: int = 1,
    block_out: int = _BLOCK_OUT,
) -> torch.Tensor:
    """``out = dequant(qv, s) @ x`` for one row.

    ``x``: ``[in]`` or ``[1, in]`` FP32/BF16/FP16 CUDA; ``qv``:
    ``[out, in/256, 192]`` uint8 (4 six-bit values per 3 bytes); ``s``: ``[out, in/256, 16]`` FP32.
    Returns FP32 ``[out]`` (the softcap epilogue is the caller's).
    """
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        raise ValueError("x must be a CUDA tensor")
    if x.ndim == 2 and x.shape[0] == 1:
        x = x[0]
    if x.ndim != 1:
        raise ValueError("x must have shape [in] or [1, in]")
    in_dim = x.shape[0]
    if in_dim % 256 != 0:
        raise ValueError("in_dim must be divisible by 256")
    if qv.ndim != 3 or qv.dtype != torch.uint8:
        raise ValueError("qv must be uint8 [out, in/256, 192] (6-bit packed)")
    if s.ndim != 3 or s.dtype != torch.float32:
        raise ValueError("s must be FP32 [out, in/256, 16]")
    if qv.shape[1] != in_dim // 256 or s.shape[1] != in_dim // 256:
        raise ValueError("block count must equal in_dim / 256")
    if tuple(qv.shape[:2]) != tuple(s.shape[:2]) or qv.shape[2] != 192 \
            or s.shape[2] != 16:
        raise ValueError("qv/s block layout mismatch")
    if qv.device != x.device or s.device != x.device:
        raise ValueError("qv/s must be on the same device as x")
    if splits < 1:
        raise ValueError("splits must be >= 1")

    out_dim = qv.shape[0]
    num_blocks = qv.shape[1]
    partials = torch.empty(
        (splits, out_dim), device=x.device, dtype=torch.float32
    )
    _q6k_head_kernel[(triton.cdiv(out_dim, block_out), splits)](
        x,
        qv,
        s,
        partials,
        qv.stride(0),
        s.stride(0),
        OUT_DIM=out_dim,
        NUM_BLOCKS=num_blocks,
        SPLITS=splits,
        BLOCK_OUT=block_out,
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


__all__ = ["q6k_head_gemv"]
