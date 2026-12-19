"""Fused short (depthwise) convolution for the static adapters.

Replaces the torch op chain (cat history, per-lag tap multiply-add,
divide, round, copy history back) with two Triton launches: the
convolution itself, reading history rows directly from the conv
buffer, and a small history-shift kernel that runs after it (so
history reads in the convolution can never race the update).

Math matches the port's ``_short_conv`` / ``_short_conv_batched``:
``out[t] = round((sum_lag tap_eff[lag] * window[t - lag]) + x[t])
/ sqrt(terms))`` where ``window`` is ``[history; x]`` and
``tap_eff`` optionally adds per-head dynamic taps broadcast over
channel groups.  ``terms`` is ``width + 1`` (static) or
``2 * width + 1`` (dynamic), passed precomputed by the wrapper.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_BLOCK_C = 256


@triton.jit
def _short_conv_kernel(
    x_ptr,
    hist_ptr,
    taps_ptr,
    dyn_ptr,
    out_ptr,
    res_ptr,
    delta_ptr,
    stride_x_tok,
    stride_h_row,
    stride_tap_chan,
    stride_tap_lag,
    stride_dyn_tok,
    stride_dyn_head,
    stride_out_tok,
    stride_res_tok,
    stride_delta_tok,
    hist_seq_stride,
    CHANNELS: tl.constexpr,
    WIDTH: tl.constexpr,
    HIST_ROWS: tl.constexpr,
    HAS_DYNAMIC: tl.constexpr,
    GROUP: tl.constexpr,
    ROUND_BF16: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    TERMS_SQRT: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BATCHED_SEQ: tl.constexpr,
):
    token = tl.program_id(axis=0)
    c_block = tl.program_id(axis=1)
    cols = c_block * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cols < CHANNELS

    x_vals = tl.load(
        x_ptr + token * stride_x_tok + cols, mask=cmask, other=0.0
    ).to(tl.float32)
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)

    for lag in tl.static_range(WIDTH):
        if BATCHED_SEQ:
            # Each token owns a full history region: its window is
            # [own history rows][own x row], so the token does not shift w.
            w = WIDTH - 1 - lag
        else:
            w = (WIDTH - 1 - lag) + token
        if lag == 0:
            src = x_vals
        else:
            hist_vals = tl.load(
                hist_ptr + (token * hist_seq_stride + w) * stride_h_row + cols,
                mask=cmask & (w < HIST_ROWS),
                other=0.0,
            ).to(tl.float32)
            if BATCHED_SEQ:
                x_row = token
            else:
                x_row = w - HIST_ROWS
            x_src = tl.load(
                x_ptr + x_row * stride_x_tok + cols,
                mask=cmask & (w >= HIST_ROWS),
                other=0.0,
            ).to(tl.float32)
            src = tl.where(w < HIST_ROWS, hist_vals, x_src)
        tap = tl.load(
            taps_ptr
            + cols * stride_tap_chan
            + (WIDTH - 1 - lag) * stride_tap_lag,
            mask=cmask,
            other=0.0,
        ).to(tl.float32)
        if HAS_DYNAMIC:
            dyn_head = cols // GROUP
            dyn = tl.load(
                dyn_ptr
                + token * stride_dyn_tok
                + dyn_head * stride_dyn_head
                + lag,
                mask=cmask,
                other=0.0,
            ).to(tl.float32)
            tap = tap + dyn
        acc += tap * src

    result = (acc + x_vals) / TERMS_SQRT
    if ROUND_BF16:
        result = result.to(tl.bfloat16).to(tl.float32)
    tl.store(
        out_ptr + token * stride_out_tok + cols, result, mask=cmask
    )
    if HAS_RESIDUAL:
        # MoE tail: delta = bf16_round(result + residual) - residual,
        # exactly the caller's round(residual + ffn_out) - residual.
        res = tl.load(
            res_ptr + token * stride_res_tok + cols, mask=cmask, other=0.0
        ).to(tl.float32)
        delta = (result + res).to(tl.bfloat16).to(tl.float32) - res
        tl.store(
            delta_ptr + token * stride_delta_tok + cols, delta, mask=cmask
        )


@triton.jit
def _short_conv_hist_seq_kernel(
    hist_ptr,
    x_ptr,
    stride_h_row,
    stride_x_tok,
    hist_seq_stride,
    CHANNELS: tl.constexpr,
    HIST_ROWS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    # Batched decode: one token per sequence, so each sequence's history
    # region shifts by exactly one row (the existing kernel shifts a whole
    # multi-token window of one sequence).
    token = tl.program_id(axis=0)
    c_block = tl.program_id(axis=1)
    cols = c_block * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cols < CHANNELS
    base = hist_ptr + token * hist_seq_stride * stride_h_row
    for j in tl.static_range(HIST_ROWS - 1):
        value = tl.load(base + (j + 1) * stride_h_row + cols, mask=cmask)
        tl.store(base + j * stride_h_row + cols, value, mask=cmask)
    last = tl.load(x_ptr + token * stride_x_tok + cols, mask=cmask)
    tl.store(base + (HIST_ROWS - 1) * stride_h_row + cols, last, mask=cmask)


@triton.jit
def _short_conv_hist_kernel(
    hist_ptr,
    x_ptr,
    stride_h_row,
    stride_x_tok,
    count,
    CHANNELS: tl.constexpr,
    HIST_ROWS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    c_block = tl.program_id(axis=0)
    cols = c_block * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cols < CHANNELS
    total = HIST_ROWS + count
    for j in tl.static_range(HIST_ROWS):
        w = total - HIST_ROWS + j
        hist_vals = tl.load(
            hist_ptr + w * stride_h_row + cols,
            mask=cmask & (w < HIST_ROWS),
            other=0.0,
        ).to(tl.float32)
        x_vals = tl.load(
            x_ptr + (w - HIST_ROWS) * stride_x_tok + cols,
            mask=cmask & (w >= HIST_ROWS),
            other=0.0,
        ).to(tl.float32)
        src = tl.where(w < HIST_ROWS, hist_vals, x_vals)
        tl.store(hist_ptr + j * stride_h_row + cols, src, mask=cmask)


def short_conv_fused(x, hist, taps, dynamic=None, round_bf16=False,
                     residual=None, delta_out=None, hist_seq_stride=0):
    """Fused short conv over ``x`` [T, C] with history update.

    ``hist``: [width-1, C] buffer updated in place to the last
    ``width-1`` window rows.  ``taps``: [C, width] oldest-first.
    ``dynamic``: optional [T, heads, width] per-token tap offsets
    broadcast over channel groups of ``C // heads``.
    ``residual``/``delta_out``: optional [T, C] FP32 tensors; when
    given, the kernel also writes
    ``delta_out = bf16_round(out + residual) - residual`` (the MoE
    tail's rounding point) in the same launch.
    ``hist_seq_stride``: rows of history per token (> 0 = batched decode:
    each token owns its own history region and the update shifts each
    region by one row).
    Returns the rounded output (FP32 when ``round_bf16`` else
    ``x.dtype``), matching the port's ``_round`` epilogue.
    """
    if x.ndim != 2:
        raise ValueError("x must have shape [tokens, channels]")
    toks, channels = x.shape
    if taps.ndim != 2 or taps.shape[0] != channels:
        raise ValueError("taps must have shape [channels, width]")
    width = taps.shape[-1]
    if hist_seq_stride > 0:
        if hist.shape != (toks * (width - 1), channels):
            raise ValueError(
                f"batched hist must have shape "
                f"[{toks * (width - 1)}, {channels}], got {tuple(hist.shape)}"
            )
    elif hist.shape != (width - 1, channels):
        raise ValueError(
            f"hist must have shape [{width - 1}, {channels}], "
            f"got {tuple(hist.shape)}"
        )
    if dynamic is not None:
        if dynamic.ndim != 3 or dynamic.shape[0] != toks \
                or dynamic.shape[2] != width:
            raise ValueError("dynamic must have shape [tokens, heads, width]")
        if channels % dynamic.shape[1] != 0:
            raise ValueError("channels must divide by dynamic heads")
    out_dtype = torch.float32 if round_bf16 else x.dtype
    out = torch.empty((toks, channels), device=x.device, dtype=out_dtype)
    if toks == 0:
        return out
    has_res = residual is not None
    if has_res and (delta_out is None or delta_out.shape != residual.shape):
        raise ValueError("residual needs a matching delta_out [T, C]")
    terms = (2 * width + 1) if dynamic is not None else (width + 1)
    has_dyn = dynamic is not None
    group = channels // dynamic.shape[1] if has_dyn else 1
    grid = (toks, triton.cdiv(channels, _BLOCK_C))
    _short_conv_kernel[grid](
        x,
        hist,
        taps,
        dynamic if has_dyn else x,
        out,
        residual if has_res else x,
        delta_out if has_res else out,
        x.stride(0),
        hist.stride(0) if hist.ndim == 2 else 1,
        taps.stride(0),
        taps.stride(1),
        dynamic.stride(0) if has_dyn else 0,
        dynamic.stride(1) if has_dyn else 0,
        out.stride(0),
        residual.stride(0) if has_res else 0,
        delta_out.stride(0) if has_res else 0,
        int(hist_seq_stride),
        CHANNELS=channels,
        WIDTH=width,
        HIST_ROWS=width - 1,
        HAS_DYNAMIC=has_dyn,
        GROUP=group,
        ROUND_BF16=bool(round_bf16),
        HAS_RESIDUAL=has_res,
        TERMS_SQRT=float(math.sqrt(terms)),
        BLOCK_C=_BLOCK_C,
        BATCHED_SEQ=hist_seq_stride > 0,
        num_warps=4,
    )
    if width > 1:
        if hist_seq_stride > 0:
            _short_conv_hist_seq_kernel[
                (toks, triton.cdiv(channels, _BLOCK_C))
            ](
                hist,
                x,
                hist.stride(0),
                x.stride(0),
                int(hist_seq_stride),
                CHANNELS=channels,
                HIST_ROWS=width - 1,
                BLOCK_C=_BLOCK_C,
                num_warps=4,
            )
        else:
            _short_conv_hist_kernel[(triton.cdiv(channels, _BLOCK_C),)](
                hist,
                x,
                hist.stride(0),
                x.stride(0),
                toks,
                CHANNELS=channels,
                HIST_ROWS=width - 1,
                BLOCK_C=_BLOCK_C,
                num_warps=4,
            )
    return out


__all__ = ["short_conv_fused"]
