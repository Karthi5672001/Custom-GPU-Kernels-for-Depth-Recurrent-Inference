"""Static-shape Q4_K grouped expert GEMV/GEMM (decode-oriented).

Mirrors ``q8_grouped_gemm_static.q8_grouped_expert_gemm_static`` -- one
program per (token, slot) x output block, expert id loaded in-kernel, no
host syncs, CUDA-graph capturable -- but the weights are Q4_K super-blocks
(256 values: 4-bit quants, 6-bit sub-block scales/mins, fp16 super-block
scale/min scale), split by the loader's ``q4k_expert_blocks`` into
``(qs, sc, mn, d, dmin)``.

Weight of element ``l`` of sub-block ``s``: ``d * sc[s] * q - dmin * mn[s]``.
Each 32-byte chunk of ``qs`` holds sub-block ``2c`` in its low nibbles and
``2c+1`` in its high nibbles.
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

_BLOCK_OUT = 32
_NUM_WARPS = 4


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
        acc += tl.sum(tl.sum(w_low * x_even[None, :, :], axis=2), axis=1)
        acc += tl.sum(tl.sum(w_high * x_odd[None, :, :], axis=2), axis=1)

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
) -> torch.Tensor:
    """Static-launch grouped Q4_K expert GEMV (see module docstring).

    ``x: [T, in]``, ``expert_ids: [T, S]``, ``qs: [E, out, in/256, 128]``
    uint8, ``sc``/``mn``: ``[E, out, in/256, 8]`` uint8, ``d``/``dmin``:
    ``[E, out, in/256]`` FP16.  Returns FP32 ``[T, S, out]``.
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
        num_warps=_NUM_WARPS,
    )
    return output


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


__all__ = ["q4k_grouped_expert_gemm_static"]
