"""Static-shape Q5_0 grouped expert GEMV (decode).

Mirrors ``q8_grouped_gemm_static.q8_grouped_expert_gemm_static`` -- one
program per (token, slot) x output block, expert id loaded in-kernel, no
host syncs, CUDA-graph capturable -- but reads native Q5_0 blocks
(22 bytes per 32 values: fp16 scale, 4 high-bit bytes, 16 nibble bytes)
instead of the Q8 re-expression, so the Q5_0 half of ``ffn_down_exps``
costs 22/34 of the bytes.

Value ``j`` of a block: ``(((q & 0xF) | high_bit(j)) - 16) * d`` for the
low nibbles (``j < 16``) and ``(((q >> 4) | high_bit(j)) - 16) * d`` for
the high nibbles, where ``q`` is the 16-byte nibble array and
``high_bit(j)`` is bit ``j`` of the 32-bit ``qh`` word, shifted into the
5th bit position.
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
def _q50_static_kernel(
    x_ptr,
    ids_ptr,
    qs_ptr,
    qh_ptr,
    d_ptr,
    out_ptr,
    weights_ptr,
    stride_x_row,
    stride_id_row,
    stride_qs_expert,
    stride_qs_out,
    stride_qh_expert,
    stride_qh_out,
    stride_d_expert,
    stride_d_out,
    stride_out_token,
    stride_out_slot,
    stride_w_row,
    OUT_DIM: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    WEIGHTED: tl.constexpr,
    ROUND_BF16: tl.constexpr,
):
    pid_slot = tl.program_id(axis=0)
    pid_o = tl.program_id(axis=1)

    token = pid_slot // NUM_SLOTS
    slot = pid_slot % NUM_SLOTS
    expert = tl.load(ids_ptr + token * stride_id_row + slot)

    out_offsets = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_offsets < OUT_DIM
    j = tl.arange(0, 16)

    acc = tl.zeros([BLOCK_OUT], dtype=tl.float32)
    for blk in range(NUM_BLOCKS):
        db = tl.load(
            d_ptr
            + expert * stride_d_expert
            + out_offsets * stride_d_out
            + blk,
            mask=out_mask,
            other=0.0,
        ).to(tl.float32)
        qhb = tl.load(
            qh_ptr
            + expert * stride_qh_expert
            + out_offsets * stride_qh_out
            + blk,
            mask=out_mask,
            other=0,
        )
        q = tl.load(
            qs_ptr
            + expert * stride_qs_expert
            + out_offsets[:, None] * stride_qs_out
            + blk * 16
            + j[None, :],
            mask=out_mask[:, None],
            other=0,
        ).to(tl.int32)
        x_lo = tl.load(
            x_ptr + token * stride_x_row + blk * 32 + j
        ).to(tl.float32)
        x_hi = tl.load(
            x_ptr + token * stride_x_row + blk * 32 + 16 + j
        ).to(tl.float32)
        xh0 = ((qhb[:, None] >> j[None, :]) & 1) << 4
        xh1 = ((qhb[:, None] >> (j[None, :] + 16)) & 1) << 4
        lo = ((q & 0xF) | xh0).to(tl.float32) - 16.0
        hi = ((q >> 4) | xh1).to(tl.float32) - 16.0
        acc += tl.sum(lo * db[:, None] * x_lo[None, :], axis=1)
        acc += tl.sum(hi * db[:, None] * x_hi[None, :], axis=1)

    if WEIGHTED:
        if ROUND_BF16:
            acc = acc.to(tl.bfloat16).to(tl.float32)
        acc *= tl.load(weights_ptr + pid_slot * stride_w_row).to(tl.float32)
    tl.store(
        out_ptr
        + token * stride_out_token
        + slot * stride_out_slot
        + out_offsets,
        acc,
        mask=out_mask,
    )


def q5_0_grouped_expert_gemm_static(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    qs: torch.Tensor,
    qh: torch.Tensor,
    d: torch.Tensor,
    row_weights: torch.Tensor | None = None,
    round_bf16: bool = False,
    block_out: int | None = None,
) -> torch.Tensor:
    """Static-launch grouped Q5_0 expert GEMV.

    ``x: [T, in]``, ``expert_ids: [T, S]``, ``qs: [E, out, in/32, 16]``
    uint8, ``qh: [E, out, in/32]`` int32, ``d: [E, out, in/32]`` FP16.
    ``row_weights`` ([T*S]) applies the MoE down epilogue (BF16 round iff
    ``round_bf16``, then multiply).  Returns FP32 ``[T, S, out]``.
    """
    _validate_inputs(x, expert_ids, qs, qh, d)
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

    weighted = row_weights is not None
    if weighted:
        rw = row_weights.reshape(-1)
        if rw.numel() != num_tokens * num_slots:
            raise ValueError(
                "row_weights must have one entry per (token, slot) row"
            )
        if not rw.is_contiguous():
            rw = rw.contiguous()
    else:
        rw = x

    wide_block_out = _BLOCK_OUT if block_out is None else int(block_out)
    if wide_block_out < 1:
        raise ValueError("block_out must be >= 1")
    _q50_static_kernel[
        (num_tokens * num_slots, triton.cdiv(out_dim, wide_block_out))
    ](
        x,
        expert_ids,
        qs,
        qh,
        d,
        output,
        rw,
        x.stride(0),
        expert_ids.stride(0),
        qs.stride(0),
        qs.stride(1),
        qh.stride(0),
        qh.stride(1),
        d.stride(0),
        d.stride(1),
        output.stride(0),
        output.stride(1),
        rw.stride(0) if weighted else 0,
        OUT_DIM=out_dim,
        NUM_BLOCKS=num_blocks,
        NUM_SLOTS=num_slots,
        BLOCK_OUT=wide_block_out,
        WEIGHTED=weighted,
        ROUND_BF16=bool(round_bf16),
        num_warps=_NUM_WARPS,
    )
    return output


def _validate_inputs(x, expert_ids, qs, qh, d):
    for name, tensor in (
        ("x", x),
        ("expert_ids", expert_ids),
        ("qs", qs),
        ("qh", qh),
        ("d", d),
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
    if x.shape[1] % 32 != 0:
        raise ValueError("in_dim must be divisible by 32")

    if expert_ids.ndim != 2 or expert_ids.shape[0] != x.shape[0]:
        raise ValueError("expert_ids must have shape [num_tokens, slots]")
    if expert_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("expert_ids must be int32 or int64")
    if expert_ids.device != x.device:
        raise ValueError("expert_ids and x must be on the same device")

    if d.ndim != 3:
        raise ValueError("d must have shape [experts, out, blocks]")
    if d.dtype != torch.float16:
        raise TypeError("d must be FP16")
    if d.shape[2] != x.shape[1] // 32:
        raise ValueError("block count must equal in_dim / 32")
    expected = (d.shape[0], d.shape[1], d.shape[2])
    if qs.ndim != 4 or tuple(qs.shape[:3]) != expected or qs.shape[3] != 16:
        raise ValueError(
            f"qs must have shape [E, out, blocks, 16], got {tuple(qs.shape)}"
        )
    if qs.dtype != torch.uint8:
        raise TypeError("qs must be uint8")
    if qh.ndim != 3 or tuple(qh.shape) != expected:
        raise ValueError(
            f"qh must have shape {expected}, got {tuple(qh.shape)}"
        )
    if qh.dtype not in (torch.int32, torch.uint32):
        raise TypeError("qh must be int32 (or uint32)")
    qs_ok = qs.device == x.device
    qh_ok = qh.device == x.device
    d_ok = d.device == x.device
    if not (qs_ok and qh_ok and d_ok):
        raise ValueError("weights and x must be on the same device")


__all__ = ["q5_0_grouped_expert_gemm_static"]
