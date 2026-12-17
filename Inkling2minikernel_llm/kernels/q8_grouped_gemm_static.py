"""Static-shape Q8_0 grouped expert GEMM (decode-oriented).

Computes ``out[t, s, :] = W[expert_ids[t, s]] @ x[t]`` like
``q8_grouped_gemm.q8_grouped_expert_gemm``, but the launch is a pure
function of tensor *shapes*: grid ``(T*S, cdiv(out, BLOCK_OUT))``, one
program per (token, slot) x output block, expert id loaded in-kernel.
No sorting, no ``unique``, no host ``.item()`` syncs -- the wrapper
performs shape/dtype checks only, so the launch is CUDA-graph
capturable and free of allocator/sync overhead per call.

Trade-off: unlike the grouped kernel (which shares weight tiles
across tokens routed to the same expert via ``tl.dot``), each slot
streams its expert's weights independently with FP32 FMA
accumulation. That is the right shape for decode (T=1, S=8: pure
GEMV, weight-bandwidth bound) and slightly *more* accurate than the
grouped kernel's BF16 dot path. For large T prefer
``q8_grouped_expert_gemm``.

Expert ids are intentionally NOT range-checked on the host (that
would require a sync); callers must guarantee ``0 <= ids < E``.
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

_BLOCK_OUT = 64
_BLOCK_K = 32  # one Q8_0 block per K iteration (fixed by the format)
_NUM_WARPS = 4
_NUM_STAGES = 3  # software-pipeline depth for the wide decode kernel
# Tensor-core (M=16 padded dot) accumulation for the wide decode kernel.
# Env override Q8_MOE_DOT=1 for A/B measurement; the default is set to
# the measured winner (see commit message).
import os as _os

_USE_DOT_DEFAULT = _os.environ.get("Q8_MOE_DOT", "0") == "1"


@triton.jit
def _q8_static_kernel(
    x_ptr,
    ids_ptr,
    scales_ptr,
    quants_ptr,
    out_ptr,
    stride_x_row,
    stride_id_row,
    stride_scale_expert,
    stride_quant_expert,
    stride_quant_out,
    stride_out_token,
    stride_out_slot,
    OUT_DIM: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_slot = tl.program_id(axis=0)
    pid_o = tl.program_id(axis=1)

    token = pid_slot // NUM_SLOTS
    slot = pid_slot % NUM_SLOTS
    expert = tl.load(ids_ptr + token * stride_id_row + slot)

    out_offsets = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_offsets < OUT_DIM
    k_offsets = tl.arange(0, BLOCK_K)

    acc = tl.zeros([BLOCK_OUT], dtype=tl.float32)
    for block_idx in range(NUM_BLOCKS):
        scales = tl.load(
            scales_ptr
            + expert * stride_scale_expert
            + out_offsets * NUM_BLOCKS
            + block_idx,
            mask=out_mask,
            other=0.0,
        ).to(tl.float32)
        quants = tl.load(
            quants_ptr
            + expert * stride_quant_expert
            + out_offsets[:, None] * stride_quant_out
            + block_idx * BLOCK_K
            + k_offsets[None, :],
            mask=out_mask[:, None],
            other=0.0,
        )
        x_chunk = tl.load(
            x_ptr
            + token * stride_x_row
            + block_idx * BLOCK_K
            + k_offsets
        ).to(tl.float32)
        weights = quants.to(tl.float32) * scales[:, None]
        acc += tl.sum(weights * x_chunk[None, :], axis=1)

    tl.store(
        out_ptr
        + token * stride_out_token
        + slot * stride_out_slot
        + out_offsets,
        acc,
        mask=out_mask,
    )


@triton.jit
def _q8_static_wide_kernel(
    x_ptr,
    ids_ptr,
    scales_ptr,
    quants_ptr,
    out_ptr,
    stride_x_row,
    stride_id_row,
    stride_scale_expert,
    stride_quant_expert,
    stride_quant_out,
    stride_out_token,
    stride_out_slot,
    weights_ptr,
    stride_w,
    OUT_DIM: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_KBLOCKS: tl.constexpr,
    WEIGHTED: tl.constexpr,
    ROUND_BF16: tl.constexpr,
    USE_DOT: tl.constexpr,
):
    # Wide-tile variant: loads NUM_KBLOCKS Q8 blocks per iteration as one
    # contiguous [BLOCK_OUT, BLOCK_K] tile (better DRAM sector locality
    # when experts stream cold).  Requires NUM_BLOCKS % NUM_KBLOCKS == 0.
    # WEIGHTED (MoE down epilogue): optionally BF16-round the acc
    # (matching the caller's per-slot round) and multiply by the
    # routing weight for this slot before storing -- no atomics, so
    # the result stays deterministic; the caller sums slots.
    pid_slot = tl.program_id(axis=0)
    pid_o = tl.program_id(axis=1)

    token = pid_slot // NUM_SLOTS
    slot = pid_slot % NUM_SLOTS
    expert = tl.load(ids_ptr + token * stride_id_row + slot)

    out_offsets = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_offsets < OUT_DIM
    k_offsets = tl.arange(0, BLOCK_K)
    kb_offsets = tl.arange(0, NUM_KBLOCKS)

    acc = tl.zeros([BLOCK_OUT], dtype=tl.float32)
    m_offsets = tl.arange(0, 16)
    acc_dot = tl.zeros([16, BLOCK_OUT], dtype=tl.float32)
    for group in range(0, NUM_BLOCKS, NUM_KBLOCKS):
        scales = tl.load(
            scales_ptr
            + expert * stride_scale_expert
            + out_offsets[:, None] * NUM_BLOCKS
            + (group + kb_offsets)[None, :],
            mask=out_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        quants = tl.load(
            quants_ptr
            + expert * stride_quant_expert
            + out_offsets[:, None] * stride_quant_out
            + group * 32
            + k_offsets[None, :],
            mask=out_mask[:, None],
            other=0.0,
        )
        x_chunk = tl.load(
            x_ptr + token * stride_x_row + group * 32 + k_offsets
        ).to(tl.float32)
        q3 = tl.reshape(quants, (BLOCK_OUT, NUM_KBLOCKS, 32))
        x3 = tl.reshape(x_chunk, (NUM_KBLOCKS, 32))
        weights = q3.to(tl.float32) * scales[:, :, None]
        if USE_DOT:
            # Tensor-core accumulation (M=16 padded): avoids
            # materializing the [BLOCK_OUT, NUM_KBLOCKS, 32] FP32
            # product in registers (spill-prone); the 16x redundant
            # compute is free at ~1 FLOP/byte.
            w_tile = tl.reshape(
                weights, (BLOCK_OUT, NUM_KBLOCKS * 32)
            ).to(tl.bfloat16)
            x_flat = tl.reshape(
                x_chunk, (NUM_KBLOCKS * 32,)
            ).to(tl.bfloat16)
            x_rows = tl.where(
                m_offsets[:, None] == 0, x_flat[None, :], 0.0
            )
            acc_dot = tl.dot(x_rows, tl.trans(w_tile), acc_dot)
        else:
            acc += tl.sum(tl.sum(weights * x3[None, :, :], axis=2), axis=1)

    if USE_DOT:
        acc = tl.sum(
            tl.where(m_offsets[:, None] == 0, acc_dot, 0.0), axis=0
        )
    if WEIGHTED:
        if ROUND_BF16:
            acc = acc.to(tl.bfloat16).to(tl.float32)
        w = tl.load(weights_ptr + pid_slot * stride_w).to(tl.float32)
        acc = acc * w
    tl.store(
        out_ptr
        + token * stride_out_token
        + slot * stride_out_slot
        + out_offsets,
        acc,
        mask=out_mask,
    )


@triton.jit
def _q8_static_wide_split_kernel(
    x_ptr,
    ids_ptr,
    scales_ptr,
    quants_ptr,
    part_ptr,
    stride_x_row,
    stride_id_row,
    stride_scale_expert,
    stride_quant_expert,
    stride_quant_out,
    stride_part_split,
    stride_part_row,
    OUT_DIM: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    NUM_KBLOCKS: tl.constexpr,
    SPLITS: tl.constexpr,
    NEEDS_KMASK: tl.constexpr,
):
    # Split-K variant of _q8_static_wide_kernel: the K loop is
    # partitioned across SPLITS programs (more CTAs to hide DRAM
    # latency at T=1, where the plain kernel has only T*S programs per
    # out-block).  Partials go to a [SPLITS, T*S, out] buffer reduced
    # in fixed order by _static_split_reduce_kernel (no atomics).
    pid_slot = tl.program_id(axis=0)
    pid_o = tl.program_id(axis=1)
    pid_s = tl.program_id(axis=2)

    token = pid_slot // NUM_SLOTS
    slot = pid_slot % NUM_SLOTS
    expert = tl.load(ids_ptr + token * stride_id_row + slot)

    out_offsets = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_offsets < OUT_DIM
    k_offsets = tl.arange(0, NUM_KBLOCKS * 32)
    kb_offsets = tl.arange(0, NUM_KBLOCKS)

    total_iters = NUM_BLOCKS // NUM_KBLOCKS
    iters_per_split = tl.cdiv(total_iters, SPLITS)
    it_start = pid_s * iters_per_split
    it_end = tl.minimum(it_start + iters_per_split, total_iters)

    acc = tl.zeros([BLOCK_OUT], dtype=tl.float32)
    for it in range(it_start, it_end):
        group = it * NUM_KBLOCKS
        if NEEDS_KMASK:
            valid = (group + kb_offsets) < NUM_BLOCKS
            scales = tl.load(
                scales_ptr
                + expert * stride_scale_expert
                + out_offsets[:, None] * NUM_BLOCKS
                + (group + kb_offsets)[None, :],
                mask=out_mask[:, None] & valid[None, :],
                other=0.0,
            ).to(tl.float32)
            quants = tl.load(
                quants_ptr
                + expert * stride_quant_expert
                + out_offsets[:, None] * stride_quant_out
                + group * 32
                + k_offsets[None, :],
                mask=out_mask[:, None] & valid[None, :],
                other=0,
            )
            x_chunk = tl.load(
                x_ptr + token * stride_x_row + group * 32 + k_offsets,
                mask=valid,
                other=0.0,
            ).to(tl.float32)
        else:
            scales = tl.load(
                scales_ptr
                + expert * stride_scale_expert
                + out_offsets[:, None] * NUM_BLOCKS
                + (group + kb_offsets)[None, :],
                mask=out_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            quants = tl.load(
                quants_ptr
                + expert * stride_quant_expert
                + out_offsets[:, None] * stride_quant_out
                + group * 32
                + k_offsets[None, :],
                mask=out_mask[:, None],
                other=0,
            )
            x_chunk = tl.load(
                x_ptr + token * stride_x_row + group * 32 + k_offsets
            ).to(tl.float32)
        q3 = tl.reshape(quants, (BLOCK_OUT, NUM_KBLOCKS, 32))
        x3 = tl.reshape(x_chunk, (NUM_KBLOCKS, 32))
        weights = q3.to(tl.float32) * scales[:, :, None]
        acc += tl.sum(tl.sum(weights * x3[None, :, :], axis=2), axis=1)

    tl.store(
        part_ptr
        + pid_s * stride_part_split
        + pid_slot * stride_part_row
        + out_offsets,
        acc,
        mask=out_mask,
    )


@triton.jit
def _static_split_reduce_kernel(
    part_ptr,
    out_ptr,
    stride_part_split,
    stride_part_row,
    stride_out_row,
    OUT_DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Fixed-order sum over splits: deterministic (no atomics).
    # Rows are the flattened [T * S] axis; callers keep the output
    # [T, S, out] contiguous so row r lives at r * stride_out_row.
    row = tl.program_id(axis=0)
    cols = tl.program_id(axis=1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < OUT_DIM
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for s in tl.static_range(SPLITS):
        acc += tl.load(
            part_ptr + s * stride_part_split + row * stride_part_row + cols,
            mask=mask,
            other=0.0,
        )
    tl.store(out_ptr + row * stride_out_row + cols, acc, mask=mask)


def q8_grouped_expert_gemm_static(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scales: torch.Tensor,
    quants: torch.Tensor,
    splits: int = 1,
    row_weights: torch.Tensor | None = None,
    round_bf16: bool = False,
    use_dot: bool | None = None,
    num_kblocks: int | None = None,
    block_out: int | None = None,
) -> torch.Tensor:
    """Static-launch grouped Q8 expert GEMM (see module docstring).

    ``x: [T, in]``, ``expert_ids: [T, S]`` int64/int32,
    ``scales: [E, out, in/32]`` FP16, ``quants: [E, out, in/32, 32]``
    int8. Returns FP32 ``[T, S, out]``. No host syncs; ids unchecked.

    ``splits > 1`` partitions the K loop across programs (more CTAs at
    T=1) and reduces partials in fixed order -- deterministic, same
    tolerance class as the plain kernel (FP32 accumulation order
    differs).

    ``row_weights`` ([T*S] vector, wide path only) applies the MoE down
    epilogue: each slot row is BF16-rounded first iff ``round_bf16``
    (matching the caller's per-slot ``_round``), then multiplied by its
    routing weight.  No atomics -- the caller sums slots afterwards.
    """
    _validate_inputs(x, expert_ids, scales, quants)
    if splits < 1:
        raise ValueError("splits must be >= 1")

    num_tokens, in_dim = x.shape
    num_slots = expert_ids.shape[1]
    num_experts, out_dim, num_blocks = scales.shape

    output = torch.empty(
        (num_tokens, num_slots, out_dim),
        device=x.device,
        dtype=torch.float32,
    )
    if num_tokens == 0 or num_slots == 0:
        return output

    # Wide-tile dispatch (measured 1.9-2.5x faster than the narrow
    # kernel under cold-expert streaming at T=1; see
    # benchmarks/bench_static_gemv_rotating.py).  Falls back to the
    # original kernel when the block count is not divisible by 4.
    if num_blocks % 4 == 0:
        forced_kblocks = num_kblocks
        num_kblocks = 8 if num_blocks % 8 == 0 else 4
        if forced_kblocks is not None:
            num_kblocks = int(forced_kblocks)
            if num_blocks % num_kblocks != 0:
                raise ValueError(
                    "num_kblocks must divide the Q8 block count"
                )
        wide_block_out = 32
        if block_out is not None:
            wide_block_out = int(block_out)
            if wide_block_out < 1:
                raise ValueError("block_out must be >= 1")
        if splits > 1:
            partials = torch.empty(
                (splits, num_tokens * num_slots, out_dim),
                device=x.device,
                dtype=torch.float32,
            )
            _q8_static_wide_split_kernel[
                (num_tokens * num_slots, triton.cdiv(out_dim, wide_block_out), splits)
            ](
                x,
                expert_ids,
                scales,
                quants,
                partials,
                x.stride(0),
                expert_ids.stride(0),
                scales.stride(0),
                quants.stride(0),
                quants.stride(1),
                partials.stride(0),
                partials.stride(1),
                OUT_DIM=out_dim,
                NUM_BLOCKS=num_blocks,
                NUM_SLOTS=num_slots,
                BLOCK_OUT=wide_block_out,
                NUM_KBLOCKS=num_kblocks,
                SPLITS=splits,
                # Tail iterations are handled by the it_start/it_end
                # clamp; the K-block mask is only needed when the last
                # group is partial (never in this branch, since
                # num_blocks is divisible by num_kblocks here).
                NEEDS_KMASK=False,
                num_warps=_NUM_WARPS,
            )
            _static_split_reduce_kernel[
                (num_tokens * num_slots, triton.cdiv(out_dim, 1024))
            ](
                partials,
                output,
                partials.stride(0),
                partials.stride(1),
                output.stride(1),
                OUT_DIM=out_dim,
                SPLITS=splits,
                BLOCK=1024,
                num_warps=4,
            )
            return output
        grid = (
            num_tokens * num_slots,
            triton.cdiv(out_dim, wide_block_out),
        )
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
        _q8_static_wide_kernel[grid](
            x,
            expert_ids,
            scales,
            quants,
            output,
            x.stride(0),
            expert_ids.stride(0),
            scales.stride(0),
            quants.stride(0),
            quants.stride(1),
            output.stride(0),
            output.stride(1),
            rw,
            rw.stride(0) if weighted else 0,
            OUT_DIM=out_dim,
            NUM_BLOCKS=num_blocks,
            NUM_SLOTS=num_slots,
            BLOCK_OUT=wide_block_out,
            BLOCK_K=32 * num_kblocks,
            NUM_KBLOCKS=num_kblocks,
            WEIGHTED=weighted,
            ROUND_BF16=bool(round_bf16),
            USE_DOT=(
                _USE_DOT_DEFAULT if use_dot is None else bool(use_dot)
            ),
            num_warps=_NUM_WARPS,
            num_stages=_NUM_STAGES,
        )
        return output

    grid = (
        num_tokens * num_slots,
        triton.cdiv(out_dim, _BLOCK_OUT),
    )
    _q8_static_kernel[grid](
        x,
        expert_ids,
        scales,
        quants,
        output,
        x.stride(0),
        expert_ids.stride(0),
        scales.stride(0),
        quants.stride(0),
        quants.stride(1),
        output.stride(0),
        output.stride(1),
        OUT_DIM=out_dim,
        NUM_BLOCKS=num_blocks,
        NUM_SLOTS=num_slots,
        BLOCK_OUT=_BLOCK_OUT,
        BLOCK_K=_BLOCK_K,
        num_warps=_NUM_WARPS,
    )
    return output


def _validate_inputs(x, expert_ids, scales, quants):
    for name, tensor in (
        ("x", x),
        ("expert_ids", expert_ids),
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

    if scales.ndim != 3:
        raise ValueError("scales must have shape [experts, out, blocks]")
    if scales.dtype != torch.float16:
        raise TypeError(f"scales must be FP16, received {scales.dtype}")
    if scales.shape[2] != x.shape[1] // 32:
        raise ValueError("scales blocks must equal in_dim / 32")
    if scales.stride(-1) != 1:
        raise ValueError("scales must be contiguous along blocks")

    if tuple(quants.shape) != (
        scales.shape[0],
        scales.shape[1],
        scales.shape[2],
        32,
    ):
        raise ValueError(
            f"quants must have shape [E, out, blocks, 32], "
            f"received {tuple(quants.shape)}"
        )
    if quants.dtype != torch.int8:
        raise TypeError(f"quants must be int8, received {quants.dtype}")
    if quants.stride(-1) != 1:
        raise ValueError("quants must be contiguous along the block dim")
    if scales.device != x.device or quants.device != x.device:
        raise ValueError("weights and x must be on the same device")


__all__ = ["q8_grouped_expert_gemm_static"]
