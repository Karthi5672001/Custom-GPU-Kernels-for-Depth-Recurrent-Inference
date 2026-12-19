"""Q8_0 quantization for KV cache rows (full-attention slots).

Per (head, token) row of ``dim`` values, one FP32 scale per block
of 32 dims; values are rounded to int8 in [-127, 127].  Dequant is
``q * scale`` performed in the attention kernels.  Halves (vs BF16)
the bytes of full-attention KV storage, which is what makes
200k-token contexts fit next to preloaded experts on 32 GB.
Sliding-window slots stay BF16 (ring is only 1024 deep).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _kv_q8_quantize_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    pos_ptr,
    kv_offsets_ptr,
    stride_x_head,
    stride_x_tok,
    stride_q_head,
    stride_q_tok,
    stride_s_head,
    stride_s_tok,
    num_tokens,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NB: tl.constexpr,
    NB_STORE: tl.constexpr,
    HAS_KV_OFFSETS: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    head = pid // num_tokens
    tok = pid % num_tokens
    pos = tl.load(pos_ptr + tok)
    if HAS_KV_OFFSETS:
        # Batched decode: each token writes into its own KV region.
        pos = pos + tl.load(kv_offsets_ptr + tok)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    vals = tl.load(
        x_ptr + head * stride_x_head + tok * stride_x_tok + cols,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    v2 = tl.reshape(vals, (NB, 32))
    amax = tl.max(tl.abs(v2), axis=1)
    scale = amax / 127.0
    inv = tl.where(scale > 0, 1.0 / tl.maximum(scale, 1e-30), 0.0)
    scaled = v2 * inv[:, None]
    q = tl.where(
        scaled >= 0,
        tl.floor(scaled + 0.5),
        -tl.floor(0.5 - scaled),
    )
    q = tl.clamp(q, -127.0, 127.0)
    tl.store(
        q_ptr + head * stride_q_head + pos * stride_q_tok + cols,
        tl.reshape(q.to(tl.int8), (BLOCK_D,)),
        mask=mask,
    )
    blk = tl.arange(0, NB)
    tl.store(
        s_ptr + head * stride_s_head + pos * stride_s_tok + blk,
        scale,
        mask=blk < NB_STORE,
    )


def quantize_kv(x, positions, quants, scales, kv_offsets=None):
    """Quantize rows of ``x`` [heads, T, dim] into Q8 buffers.

    ``quants``: int8 [heads, L, dim]; ``scales``: FP32
    [heads, L, ceil(dim/32)]; ``positions``: int64 [T] absolute
    positions to write.  ``kv_offsets`` (int64 [T], optional): per-token
    region offset added to the position (batched decode, each sequence
    owns a contiguous region).  Graph-capturable (static shapes only).
    """
    if x.ndim != 3:
        raise ValueError("x must have shape [heads, tokens, dim]")
    heads, toks, dim = x.shape
    if tuple(quants.shape) != (heads, quants.shape[1], dim):
        raise ValueError("quants must be [heads, L, dim] matching x")
    nb_store = (dim + 31) // 32
    if tuple(scales.shape) != (heads, quants.shape[1], nb_store):
        raise ValueError("scales must be [heads, L, ceil(dim/32)]")
    if quants.dtype != torch.int8:
        raise TypeError("quants must be int8")
    if toks == 0:
        return
    block_d = max(32, triton.next_power_of_2(dim))
    nb = block_d // 32
    grid = (heads * toks,)
    _kv_q8_quantize_kernel[grid](
        x,
        quants,
        scales,
        positions,
        kv_offsets if kv_offsets is not None else positions,
        x.stride(0),
        x.stride(1),
        quants.stride(0),
        quants.stride(1),
        scales.stride(0),
        scales.stride(1),
        toks,
        D=dim,
        BLOCK_D=block_d,
        NB=nb,
        NB_STORE=nb_store,
        HAS_KV_OFFSETS=kv_offsets is not None,
        num_warps=4,
    )


def dequantize_kv(quants, scales):
    """Reference dequantization [heads, L, dim] FP32 (tests/tools)."""
    dim = quants.shape[-1]
    return quants.float() * scales.float().repeat_interleave(32, dim=-1)[
        ..., :dim
    ]


__all__ = ["quantize_kv", "dequantize_kv"]
