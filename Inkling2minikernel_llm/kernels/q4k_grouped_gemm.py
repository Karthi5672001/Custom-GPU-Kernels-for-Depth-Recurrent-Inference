"""Grouped Q4_K expert GEMV/GEMM.

Decode (GEMV): mirrors
``q8_grouped_gemm_static.q8_grouped_expert_gemm_static`` -- one program
per (token, slot) x output block, expert id loaded in-kernel, no host
syncs, CUDA-graph capturable -- but the weights are Q4_K super-blocks
(256 values: 4-bit quants, 6-bit sub-block scales/mins, fp16 super-block
scale/min scale), split by the loader's ``q4k_expert_blocks`` into
``(qs, sc, mn, d, dmin)``.

Prefill (GEMM): mirrors
``q8_grouped_gemm.q8_grouped_expert_gemm_capturable`` -- tokens are
grouped by expert with a static-shape counting sort, the grid is
``(E, out_blocks, grid_z)`` with an in-kernel stride loop over token
blocks, and each program dequantizes Q4_K weight tiles and feeds them to
``tl.dot`` tensor cores.  No ``.item()`` syncs, no data-dependent
shapes: graph-capturable end to end.

Weight of element ``l`` of sub-block ``s``: ``d * sc[s] * q - dmin * mn[s]``.
Each 32-byte chunk of ``qs`` holds sub-block ``2c`` in its low nibbles and
``2c+1`` in its high nibbles.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Grouping metadata (counting sort) is shared with the Q8 grouped GEMM so
# both kernels see the same (capture-safe) expert-major row order.
from kernels.q8_grouped_gemm import _slot_sum_kernel, _staticmeta_metadata

_ALLOWED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)

_BLOCK_OUT = 32
_NUM_WARPS = 4

# Prefill GEMM tile configuration (swept on RTX 5090, T=512, S=8,
# E=128, out=2304, in=2304: 504-543 us vs 538-545 us for the Q8 grouped
# GEMM; one Q4_K super-block per K step beat 2/4-block tiles at every
# tile size tried).
_GEMM_BLOCK_OUT = 128
_GEMM_BLOCK_TOKENS = 32
_GEMM_NUM_WARPS = 4
_GEMM_NUM_STAGES = 2


@triton.jit
def _q4k_static_kernel(
    x_ptr,
    ids_ptr,
    qs_ptr,
    sc_ptr,
    mn_ptr,
    d_ptr,
    dmin_ptr,
    out_ptr,
    stride_x_row,
    stride_id_row,
    stride_qs_expert,
    stride_qs_out,
    stride_sc_expert,
    stride_sc_out,
    stride_mn_expert,
    stride_mn_out,
    stride_d_expert,
    stride_d_out,
    stride_dmin_expert,
    stride_dmin_out,
    stride_out_token,
    stride_out_slot,
    OUT_DIM: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    USE_DOT: tl.constexpr,  # unused: the narrow path stays FP32 FMA
):
    pid_slot = tl.program_id(axis=0)
    pid_o = tl.program_id(axis=1)

    token = pid_slot // NUM_SLOTS
    slot = pid_slot % NUM_SLOTS
    expert = tl.load(ids_ptr + token * stride_id_row + slot)

    out_offsets = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_offsets < OUT_DIM
    lane = tl.arange(0, 32)

    acc = tl.zeros([BLOCK_OUT], dtype=tl.float32)
    for blk in range(NUM_BLOCKS):
        d = tl.load(
            d_ptr
            + expert * stride_d_expert
            + out_offsets * stride_d_out
            + blk,
            mask=out_mask,
            other=0.0,
        ).to(tl.float32)
        dmin = tl.load(
            dmin_ptr
            + expert * stride_dmin_expert
            + out_offsets * stride_dmin_out
            + blk,
            mask=out_mask,
            other=0.0,
        ).to(tl.float32)
        for s in tl.static_range(8):
            chunk = s // 2
            shift = (s % 2) * 4
            q = tl.load(
                qs_ptr
                + expert * stride_qs_expert
                + out_offsets[:, None] * stride_qs_out
                + blk * 128
                + chunk * 32
                + lane[None, :],
                mask=out_mask[:, None],
                other=0,
            )
            nib = ((q >> shift) & 0xF).to(tl.float32)
            sc = tl.load(
                sc_ptr
                + expert * stride_sc_expert
                + out_offsets * stride_sc_out
                + blk * 8
                + s,
                mask=out_mask,
                other=0,
            ).to(tl.float32)
            mn = tl.load(
                mn_ptr
                + expert * stride_mn_expert
                + out_offsets * stride_mn_out
                + blk * 8
                + s,
                mask=out_mask,
                other=0,
            ).to(tl.float32)
            x = tl.load(
                x_ptr
                + token * stride_x_row
                + blk * 256
                + s * 32
                + lane
            ).to(tl.float32)
            weights = nib * (d * sc)[:, None] - (dmin * mn)[:, None]
            acc += tl.sum(weights * x[None, :], axis=1)

    tl.store(
        out_ptr
        + token * stride_out_token
        + slot * stride_out_slot
        + out_offsets,
        acc,
        mask=out_mask,
    )


@triton.jit
def _q4k_static_wide_kernel(
    x_ptr,
    ids_ptr,
    qs_ptr,
    sc_ptr,
    mn_ptr,
    d_ptr,
    dmin_ptr,
    out_ptr,
    stride_x_row,
    stride_id_row,
    stride_qs_expert,
    stride_qs_out,
    stride_sc_expert,
    stride_sc_out,
    stride_mn_expert,
    stride_mn_out,
    stride_d_expert,
    stride_d_out,
    stride_dmin_expert,
    stride_dmin_out,
    stride_out_token,
    stride_out_slot,
    OUT_DIM: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    USE_DOT: tl.constexpr,
):
    # Wide-tile variant: one 128-byte load per row per super-block (the
    # whole packed nibble span) and one 8-entry load for scales/mins.
    # Sub-blocks are kept split even/odd instead of interleaved:
    #   sum_s (q_s * dsc_s - mn_s) x_s
    # = sum_c [ low(c) * dsc_even(c) * x_even(c) - mn_even(c) x_even(c)
    #         + high(c) * dsc_odd(c) * x_odd(c) - mn_odd(c) x_odd(c) ]
    # where chunk c holds sub-blocks 2c (low nibbles) and 2c+1 (high).
    pid_slot = tl.program_id(axis=0)
    pid_o = tl.program_id(axis=1)

    token = pid_slot // NUM_SLOTS
    slot = pid_slot % NUM_SLOTS
    expert = tl.load(ids_ptr + token * stride_id_row + slot)

    out_offsets = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_offsets < OUT_DIM
    lane = tl.arange(0, 32)
    chunk = tl.arange(0, 4)

    acc = tl.zeros([BLOCK_OUT], dtype=tl.float32)
    m_offsets = tl.arange(0, 16)
    acc_dot = tl.zeros([16, BLOCK_OUT], dtype=tl.float32)
    for blk in range(NUM_BLOCKS):
        d = tl.load(
            d_ptr
            + expert * stride_d_expert
            + out_offsets * stride_d_out
            + blk,
            mask=out_mask,
            other=0.0,
        ).to(tl.float32)
        dmin = tl.load(
            dmin_ptr
            + expert * stride_dmin_expert
            + out_offsets * stride_dmin_out
            + blk,
            mask=out_mask,
            other=0.0,
        ).to(tl.float32)
        sc = tl.load(
            sc_ptr
            + expert * stride_sc_expert
            + out_offsets[:, None] * stride_sc_out
            + blk * 8
            + tl.arange(0, 8)[None, :],
            mask=out_mask[:, None],
            other=0,
        ).to(tl.float32)
        mn = tl.load(
            mn_ptr
            + expert * stride_mn_expert
            + out_offsets[:, None] * stride_mn_out
            + blk * 8
            + tl.arange(0, 8)[None, :],
            mask=out_mask[:, None],
            other=0,
        ).to(tl.float32)
        sc_even, sc_odd = tl.split(tl.reshape(sc, (BLOCK_OUT, 4, 2)))
        mn_even, mn_odd = tl.split(tl.reshape(mn, (BLOCK_OUT, 4, 2)))
        q = tl.load(
            qs_ptr
            + expert * stride_qs_expert
            + out_offsets[:, None] * stride_qs_out
            + blk * 128
            + tl.arange(0, 128)[None, :],
            mask=out_mask[:, None],
            other=0,
        )
        q3 = tl.reshape(q, (BLOCK_OUT, 4, 32))
        w_low = (q3 & 0xF).to(tl.float32) * (
            d[:, None] * sc_even
        )[:, :, None] - (dmin[:, None] * mn_even)[:, :, None]
        w_high = (q3 >> 4).to(tl.float32) * (
            d[:, None] * sc_odd
        )[:, :, None] - (dmin[:, None] * mn_odd)[:, :, None]
        x_base = x_ptr + token * stride_x_row + blk * 256
        x_even = tl.load(
            x_base + chunk[:, None] * 64 + lane[None, :]
        ).to(tl.float32)
        x_odd = tl.load(
            x_base + chunk[:, None] * 64 + 32 + lane[None, :]
        ).to(tl.float32)
        if USE_DOT:
            # Tensor-core accumulation (M=16 padded): the [BLOCK_OUT, 128]
            # FP32 product tile never materialises and the MMA replaces
            # the two dependent tl.sum trees per sub-block pair.
            m_mask = m_offsets[:, None] == 0
            x_even_flat = tl.reshape(x_even, (128,)).to(tl.bfloat16)
            x_odd_flat = tl.reshape(x_odd, (128,)).to(tl.bfloat16)
            xe = tl.where(m_mask, x_even_flat[None, :], 0.0)
            xo = tl.where(m_mask, x_odd_flat[None, :], 0.0)
            acc_dot = tl.dot(
                xe,
                tl.trans(
                    tl.reshape(w_low, (BLOCK_OUT, 128)).to(tl.bfloat16)
                ),
                acc_dot,
            )
            acc_dot = tl.dot(
                xo,
                tl.trans(
                    tl.reshape(w_high, (BLOCK_OUT, 128)).to(tl.bfloat16)
                ),
                acc_dot,
            )
        else:
            acc += tl.sum(tl.sum(w_low * x_even[None, :, :], axis=2), axis=1)
            acc += tl.sum(tl.sum(w_high * x_odd[None, :, :], axis=2), axis=1)

    if USE_DOT:
        acc = tl.sum(
            tl.where(m_offsets[:, None] == 0, acc_dot, 0.0), axis=0
        )

    tl.store(
        out_ptr
        + token * stride_out_token
        + slot * stride_out_slot
        + out_offsets,
        acc,
        mask=out_mask,
    )


def q4k_grouped_expert_gemm_static(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    qs: torch.Tensor,
    sc: torch.Tensor,
    mn: torch.Tensor,
    d: torch.Tensor,
    dmin: torch.Tensor,
    block_out: int | None = None,
    wide: bool = True,
    use_dot: bool = False,
) -> torch.Tensor:
    """Static-launch grouped Q4_K expert GEMV (see module docstring).

    ``x: [T, in]``, ``expert_ids: [T, S]``, ``qs: [E, out, in/256, 128]``
    uint8, ``sc``/``mn``: ``[E, out, in/256, 8]`` uint8, ``d``/``dmin``:
    ``[E, out, in/256]`` FP16.  Returns FP32 ``[T, S, out]``.

    ``use_dot`` swaps the FP32 FMA reduction for a tensor-core MMA
    (BF16 operands, M=16 padded).  Measured at the decode shape
    (E=128, 2304x2304, T=1, S=8, rotating experts): 26.1 vs 26.5 us --
    within noise, so the default stays the FP32 FMA path (bit-closer
    to the reference).  The dot path is kept for re-measurement.
    """
    _validate_inputs(x, expert_ids, qs, sc, mn, d, dmin)
    num_tokens, in_dim = x.shape
    num_slots = expert_ids.shape[1]
    num_experts, out_dim, num_blocks = d.shape

    output = torch.empty(
        (num_tokens, num_slots, out_dim),
        device=x.device,
        dtype=torch.float32,
    )
    if num_tokens == 0 or num_slots == 0:
        return output

    wide_block_out = _BLOCK_OUT if block_out is None else int(block_out)
    if wide_block_out < 1:
        raise ValueError("block_out must be >= 1")
    grid = (
        num_tokens * num_slots,
        triton.cdiv(out_dim, wide_block_out),
    )
    kernel = _q4k_static_wide_kernel if wide else _q4k_static_kernel
    kernel[grid](
        x,
        expert_ids,
        qs,
        sc,
        mn,
        d,
        dmin,
        output,
        x.stride(0),
        expert_ids.stride(0),
        qs.stride(0),
        qs.stride(1),
        sc.stride(0),
        sc.stride(1),
        mn.stride(0),
        mn.stride(1),
        d.stride(0),
        d.stride(1),
        dmin.stride(0),
        dmin.stride(1),
        output.stride(0),
        output.stride(1),
        OUT_DIM=out_dim,
        NUM_BLOCKS=num_blocks,
        NUM_SLOTS=num_slots,
        BLOCK_OUT=wide_block_out,
        USE_DOT=bool(use_dot),
        num_warps=_NUM_WARPS,
    )
    return output


@triton.jit
def _q4k_weight_tile(
    nib,
    d,
    sc,
    dmin,
    mn,
    BLOCK_OUT: tl.constexpr,
):
    """Dequantize one 128-wide half of a Q4_K super-block to BF16.

    ``nib: [BLOCK_OUT, 4, 32]`` 0..15 nibbles for the even (or odd)
    sub-blocks, ``sc``/``mn: [BLOCK_OUT, 4]``, ``d``/``dmin``:
    ``[BLOCK_OUT]``.
    """
    dsc = d[:, None] * sc
    dmn = dmin[:, None] * mn
    weight = nib * dsc[:, :, None] - dmn[:, :, None]
    return tl.reshape(weight, (BLOCK_OUT, 128)).to(tl.bfloat16)


@triton.jit
def _q4k_grouped_kernel(
    x_ptr,
    qs_ptr,
    sc_ptr,
    mn_ptr,
    d_ptr,
    dmin_ptr,
    expert_ids_ptr,
    token_offsets_ptr,
    sorted_idx_ptr,
    out_ptr,
    weights_ptr,
    stride_x_row,
    stride_qs_expert,
    stride_qs_out,
    stride_sc_expert,
    stride_sc_out,
    stride_mn_expert,
    stride_mn_out,
    stride_d_expert,
    stride_d_out,
    stride_dmin_expert,
    stride_dmin_out,
    stride_out_token,
    stride_out_slot,
    stride_w_row,
    OUT_DIM: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    NUM_TOKEN_BLOCKS_MAX: tl.constexpr,
    GRID_Z: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    WEIGHTED_SUM: tl.constexpr,
    ROUND_BF16: tl.constexpr,
    SWIZZLE_GRID: tl.constexpr,
):
    # Like ``q8_grouped_gemm._q8_grouped_staticmeta_kernel`` but for Q4_K
    # weights: one super-block (256 values) per K step, consumed as two
    # 128-wide dots -- even sub-blocks 2c from the low nibbles, odd
    # sub-blocks 2c+1 from the high ones -- so the packed bytes are
    # loaded once and the live dequantized tile is half as large.  The
    # even/odd x tiles are gathers of 32-element sub-blocks (pure index
    # expressions), avoiding a register permute.
    if SWIZZLE_GRID:
        # Token-stride axis fastest: concurrently launched CTAs share
        # (expert, out-block) and reuse its weight tile via L2.
        pid_t = tl.program_id(axis=0)
        pid_o = tl.program_id(axis=1)
        pid_e = tl.program_id(axis=2)
    else:
        pid_e = tl.program_id(axis=0)
        pid_o = tl.program_id(axis=1)
        pid_t = tl.program_id(axis=2)

    expert = tl.load(expert_ids_ptr + pid_e)
    group_start = tl.load(token_offsets_ptr + pid_e)
    group_end = tl.load(token_offsets_ptr + pid_e + 1)

    out_offsets = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_offsets < OUT_DIM
    lane = tl.arange(0, 32)
    sub = tl.arange(0, 8)
    chunk = tl.arange(0, 4)
    # Within a super-block, sub-block s = 2c + r occupies elements
    # [s*32, (s+1)*32) of x, packed in byte c*32 + lane shifted by r*4.
    kk = tl.arange(0, 128)
    k_even = (kk // 32) * 64 + (kk % 32)
    k_odd = k_even + 32

    for tile in range(0, NUM_TOKEN_BLOCKS_MAX, GRID_Z):
        tile_start = group_start + (pid_t + tile) * BLOCK_TOKENS
        if tile_start < group_end:
            token_offsets = tile_start + tl.arange(0, BLOCK_TOKENS)
            token_mask = token_offsets < group_end
            flat_idx = tl.load(
                sorted_idx_ptr + token_offsets, mask=token_mask, other=0
            )
            tokens = flat_idx // NUM_SLOTS
            slots = flat_idx % NUM_SLOTS

            acc = tl.zeros([BLOCK_TOKENS, BLOCK_OUT], dtype=tl.float32)
            for blk in range(0, NUM_BLOCKS):
                d = tl.load(
                    d_ptr
                    + expert * stride_d_expert
                    + out_offsets * stride_d_out
                    + blk,
                    mask=out_mask,
                    other=0.0,
                ).to(tl.float32)
                dmin = tl.load(
                    dmin_ptr
                    + expert * stride_dmin_expert
                    + out_offsets * stride_dmin_out
                    + blk,
                    mask=out_mask,
                    other=0.0,
                ).to(tl.float32)
                sc = tl.load(
                    sc_ptr
                    + expert * stride_sc_expert
                    + out_offsets[:, None] * stride_sc_out
                    + blk * 8
                    + sub[None, :],
                    mask=out_mask[:, None],
                    other=0,
                ).to(tl.float32)
                mn = tl.load(
                    mn_ptr
                    + expert * stride_mn_expert
                    + out_offsets[:, None] * stride_mn_out
                    + blk * 8
                    + sub[None, :],
                    mask=out_mask[:, None],
                    other=0,
                ).to(tl.float32)
                q = tl.load(
                    qs_ptr
                    + expert * stride_qs_expert
                    + out_offsets[:, None, None] * stride_qs_out
                    + blk * 128
                    + chunk[None, :, None] * 32
                    + lane[None, None, :],
                    mask=out_mask[:, None, None],
                    other=0,
                )
                low = (q & 0xF).to(tl.float32)
                high = (q >> 4).to(tl.float32)
                sc_pair = tl.reshape(sc, (BLOCK_OUT, 4, 2))
                mn_pair = tl.reshape(mn, (BLOCK_OUT, 4, 2))
                sc_even, sc_odd = tl.split(sc_pair)
                mn_even, mn_odd = tl.split(mn_pair)
                x_even = tl.load(
                    x_ptr
                    + tokens[:, None] * stride_x_row
                    + blk * 256
                    + k_even[None, :],
                    mask=token_mask[:, None],
                    other=0.0,
                )
                x_odd = tl.load(
                    x_ptr
                    + tokens[:, None] * stride_x_row
                    + blk * 256
                    + k_odd[None, :],
                    mask=token_mask[:, None],
                    other=0.0,
                )
                if x_even.dtype == tl.float32:
                    x_even = x_even.to(tl.bfloat16)
                    x_odd = x_odd.to(tl.bfloat16)
                acc = tl.dot(
                    x_even,
                    tl.trans(
                        _q4k_weight_tile(
                            low, d, sc_even, dmin, mn_even, BLOCK_OUT
                        )
                    ),
                    acc,
                )
                acc = tl.dot(
                    x_odd,
                    tl.trans(
                        _q4k_weight_tile(
                            high, d, sc_odd, dmin, mn_odd, BLOCK_OUT
                        )
                    ),
                    acc,
                )

            vals = acc
            if WEIGHTED_SUM:
                if ROUND_BF16:
                    vals = vals.to(tl.bfloat16).to(tl.float32)
                w_row = tl.load(
                    weights_ptr + tokens * stride_w_row,
                    mask=token_mask,
                    other=0.0,
                ).to(tl.float32)
                vals = vals * w_row[:, None]
            tl.store(
                out_ptr
                + tokens[:, None] * stride_out_token
                + slots[:, None] * stride_out_slot
                + out_offsets[None, :],
                vals,
                mask=token_mask[:, None] & out_mask[None, :],
            )


def _grouped_launch(
    x,
    num_slots_in,
    qs,
    sc,
    mn,
    d,
    dmin,
    expert_ids_all,
    offsets,
    order,
    output,
    weights,
    weighted_sum,
    round_bf16,
    grid_z,
    grid_swizzle,
):
    """Launch ``_q4k_grouped_kernel`` with a shape-derived static grid."""
    num_tokens, _in_dim = x.shape
    num_experts, out_dim, _num_blocks = d.shape
    block_out = _GEMM_BLOCK_OUT
    block_tokens = _GEMM_BLOCK_TOKENS
    num_warps = _GEMM_NUM_WARPS
    num_token_blocks_max = triton.cdiv(
        num_tokens * num_slots_in, block_tokens
    )
    grid_z_actual = max(1, min(grid_z, num_token_blocks_max))
    out_blocks = triton.cdiv(out_dim, block_out)
    if grid_swizzle:
        grid = (grid_z_actual, out_blocks, num_experts)
    else:
        grid = (num_experts, out_blocks, grid_z_actual)
    _q4k_grouped_kernel[grid](
        x,
        qs,
        sc,
        mn,
        d,
        dmin,
        expert_ids_all,
        offsets,
        order.to(torch.int32),
        output,
        weights if weights is not None else x,
        x.stride(0),
        qs.stride(0),
        qs.stride(1),
        sc.stride(0),
        sc.stride(1),
        mn.stride(0),
        mn.stride(1),
        d.stride(0),
        d.stride(1),
        dmin.stride(0),
        dmin.stride(1),
        output.stride(0),
        output.stride(1) if output.ndim == 3 else 0,
        weights.stride(0) if weights is not None and weights.ndim else 0,
        OUT_DIM=out_dim,
        NUM_BLOCKS=_num_blocks,
        NUM_SLOTS=num_slots_in,
        NUM_TOKEN_BLOCKS_MAX=num_token_blocks_max,
        GRID_Z=grid_z_actual,
        BLOCK_OUT=block_out,
        BLOCK_TOKENS=block_tokens,
        WEIGHTED_SUM=bool(weighted_sum),
        ROUND_BF16=bool(round_bf16),
        SWIZZLE_GRID=bool(grid_swizzle),
        num_warps=num_warps,
        num_stages=_GEMM_NUM_STAGES,
    )


def q4k_grouped_expert_gemm_capturable(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    qs: torch.Tensor,
    sc: torch.Tensor,
    mn: torch.Tensor,
    d: torch.Tensor,
    dmin: torch.Tensor,
    grid_z: int = 4,
    grid_swizzle: bool = False,
) -> torch.Tensor:
    """Grouped Q4_K expert GEMM with a static-shape launch (graph-safe).

    ``x: [T, in]``, ``expert_ids: [T, S]``, ``qs: [E, out, in/256, 128]``
    uint8, ``sc``/``mn``: ``[E, out, in/256, 8]`` uint8, ``d``/``dmin``:
    ``[E, out, in/256]`` FP16.  Returns FP32 ``[T, S, out]``.

    Tokens are grouped by expert with the same atomic counting sort as
    :func:`q8_grouped_gemm.q8_grouped_expert_gemm_capturable`; the grid
    is ``(E, out_blocks, grid_z)`` with an in-kernel stride loop over
    token blocks, so there are no ``.item()`` syncs and no
    data-dependent shapes.  Expert-id range is not checked on the host
    (that would sync); callers must guarantee ``0 <= ids < E``.
    """
    _validate_gemm_inputs(x, expert_ids, qs, sc, mn, d, dmin)
    num_tokens, _in_dim = x.shape
    num_slots = expert_ids.shape[1]
    num_experts, out_dim, _num_blocks = d.shape
    output = torch.empty(
        (num_tokens, num_slots, out_dim),
        device=x.device,
        dtype=torch.float32,
    )
    if num_tokens == 0 or num_slots == 0:
        return output
    expert_ids_all, offsets, order = _staticmeta_metadata(
        expert_ids.reshape(-1), num_experts, x.device
    )
    _grouped_launch(
        x, num_slots, qs, sc, mn, d, dmin,
        expert_ids_all, offsets, order, output, None, False, False,
        grid_z, grid_swizzle,
    )
    return output


def q4k_grouped_expert_gemm_capturable_weighted_sum(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    qs: torch.Tensor,
    sc: torch.Tensor,
    mn: torch.Tensor,
    d: torch.Tensor,
    dmin: torch.Tensor,
    weights: torch.Tensor,
    out_slots: int,
    round_bf16: bool = False,
    grid_z: int = 4,
    grid_swizzle: bool = True,
) -> torch.Tensor:
    """Grouped Q4_K GEMM with a fused weighted-sum epilogue (MoE down).

    Same contract as
    :func:`q8_grouped_gemm.q8_grouped_expert_gemm_capturable_weighted_sum`:
    ``x`` rows are flattened (token, slot) rows, ``expert_ids`` is
    ``[rows, S_in]``, ``weights`` is the ``[rows]`` routing-weight vector
    aligned with the x rows, and the result is FP32 ``[T, out]`` equal to
    ``sum_s round(acc[t, s]) * weights[t, s]`` with ``round`` a BF16
    round-trip iff ``round_bf16``.  The per-slot rows are summed by the
    shared fixed-order reduction (deterministic).
    """
    _validate_gemm_inputs(x, expert_ids, qs, sc, mn, d, dmin)
    if out_slots < 1:
        raise ValueError("out_slots must be >= 1")
    rows, _in_dim = x.shape
    num_slots_in = expert_ids.shape[1]
    num_experts, out_dim, _num_blocks = d.shape
    if rows % out_slots != 0:
        raise ValueError(
            f"x rows ({rows}) must be divisible by out_slots ({out_slots})"
        )
    w = weights.reshape(-1)
    if w.numel() != rows:
        raise ValueError(
            f"weights must have one entry per x row ({rows}), got {w.numel()}"
        )
    if not w.is_contiguous():
        w = w.contiguous()
    num_tokens = rows // out_slots
    output = torch.empty(
        (num_tokens, out_dim), device=x.device, dtype=torch.float32
    )
    if rows == 0 or num_slots_in == 0:
        output.zero_()
        return output
    expert_ids_all, offsets, order = _staticmeta_metadata(
        expert_ids.reshape(-1), num_experts, x.device
    )
    per_slot = torch.empty(
        (rows, num_slots_in, out_dim), device=x.device, dtype=torch.float32
    )
    _grouped_launch(
        x, num_slots_in, qs, sc, mn, d, dmin,
        expert_ids_all, offsets, order, per_slot, w, True, round_bf16,
        grid_z, grid_swizzle,
    )
    _slot_sum_kernel[(num_tokens, triton.cdiv(out_dim, 1024))](
        per_slot.view(rows, out_dim),
        output,
        out_dim,
        SLOTS=out_slots,
        OUT_DIM=out_dim,
        BLOCK_H=1024,
        num_warps=4,
    )
    return output


def _validate_gemm_inputs(x, expert_ids, qs, sc, mn, d, dmin):
    """Validation for the grouped GEMM wrapper (no host syncs)."""
    _validate_inputs(x, expert_ids, qs, sc, mn, d, dmin)
    for name, tensor in (("qs", qs), ("sc", sc), ("mn", mn)):
        if tensor.stride(-1) != 1:
            raise ValueError(f"{name} must be contiguous along the last dim")
    for name, tensor in (("d", d), ("dmin", dmin)):
        if tensor.stride(-1) != 1:
            raise ValueError(f"{name} must be contiguous along blocks")


def _validate_inputs(x, expert_ids, qs, sc, mn, d, dmin):
    for name, tensor in (
        ("x", x),
        ("expert_ids", expert_ids),
        ("qs", qs),
        ("sc", sc),
        ("mn", mn),
        ("d", d),
        ("dmin", dmin),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor")

    if x.ndim != 2:
        raise ValueError("x must have shape [num_tokens, in_dim]")
    if x.dtype not in _ALLOWED_DTYPES:
        raise TypeError(f"x must use FP16/BF16/FP32, received {x.dtype}")
    if x.stride(-1) != 1:
        raise ValueError("x must be contiguous along in_dim")
    if x.shape[1] % 256 != 0:
        raise ValueError("in_dim must be divisible by 256 (Q4_K super-block)")

    if expert_ids.ndim != 2 or expert_ids.shape[0] != x.shape[0]:
        raise ValueError("expert_ids must have shape [num_tokens, slots]")
    if expert_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("expert_ids must be int32 or int64")
    if expert_ids.device != x.device:
        raise ValueError("expert_ids and x must be on the same device")

    if d.ndim != 3:
        raise ValueError("d must have shape [experts, out, blocks]")
    if d.dtype != torch.float16 or dmin.dtype != torch.float16:
        raise TypeError("d and dmin must be FP16")
    if d.shape[2] != x.shape[1] // 256:
        raise ValueError("block count must equal in_dim / 256")
    expected = (d.shape[0], d.shape[1], d.shape[2])
    for name, tensor in (("qs", qs), ("sc", sc), ("mn", mn)):
        if tensor.ndim != 4:
            raise ValueError(
                f"{name} must have shape [experts, out, blocks, width]"
            )
        if tuple(tensor.shape[:3]) != expected:
            raise ValueError(
                f"{name} first dims must be {expected}, "
                f"received {tuple(tensor.shape)}"
            )
        if tensor.dtype != torch.uint8:
            raise TypeError(f"{name} must be uint8")
    if tuple(qs.shape[3:]) != (128,):
        raise ValueError("qs must have 128 packed bytes per block")
    if tuple(sc.shape[3:]) != (8,) or tuple(mn.shape[3:]) != (8,):
        raise ValueError("sc and mn must have 8 entries per block")


__all__ = [
    "q4k_grouped_expert_gemm_static",
    "q4k_grouped_expert_gemm_capturable",
    "q4k_grouped_expert_gemm_capturable_weighted_sum",
]
