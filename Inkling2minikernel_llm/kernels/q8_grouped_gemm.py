"""Grouped Q8_0 expert GEMM kernel.

Computes ``out[t, s, :] = W[expert_ids[t, s]] @ x[t]`` for all tokens and
their 8 routed experts in one launch.  Tokens are sorted by expert on
the host (torch.argsort); the kernel grid is
``(present_experts, out_blocks, token_blocks)`` and each program loops
over K blocks, dequantizing Q8 tiles to BF16 for `tl.dot` tensor-core
execution.  Weights stay in native Q8_0 block layout
(scales ``[E, out, blocks]`` FP16, quants ``[E, out, blocks, 32]`` int8).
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
_BLOCK_TOKENS = 32
_BLOCK_K = 32
_NUM_WARPS = 4


@triton.jit
def _q8_grouped_kernel(
    x_ptr,
    scales_ptr,
    quants_ptr,
    expert_ids_ptr,
    token_offsets_ptr,
    sorted_idx_ptr,
    out_ptr,
    stride_x_row,
    stride_scale_expert,
    stride_quant_expert,
    stride_quant_out,
    stride_out_token,
    stride_out_slot,
    IN_DIM: tl.constexpr,
    OUT_DIM: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_KB: tl.constexpr,
    NEEDS_KMASK: tl.constexpr,
):
    pid_e = tl.program_id(axis=0)
    pid_o = tl.program_id(axis=1)
    pid_t = tl.program_id(axis=2)

    expert = tl.load(expert_ids_ptr + pid_e)
    group_start = tl.load(token_offsets_ptr + pid_e)
    group_end = tl.load(token_offsets_ptr + pid_e + 1)

    token_offsets = (
        group_start + pid_t * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    )
    token_mask = token_offsets < group_end
    flat_idx = tl.load(
        sorted_idx_ptr + token_offsets, mask=token_mask, other=0
    )
    tokens = flat_idx // NUM_SLOTS
    slots = flat_idx % NUM_SLOTS

    out_offsets = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_offsets < OUT_DIM
    wide_k = tl.arange(0, BLOCK_K * BLOCK_KB)
    kb_offsets = tl.arange(0, BLOCK_KB)

    acc = tl.zeros([BLOCK_TOKENS, BLOCK_OUT], dtype=tl.float32)

    for kb_start in range(0, NUM_BLOCKS, BLOCK_KB):
        if NEEDS_KMASK:
            kb_valid = (kb_start + kb_offsets) < NUM_BLOCKS
            flat_valid = (kb_start + wide_k // BLOCK_K) < NUM_BLOCKS
            scales = tl.load(
                scales_ptr
                + expert * stride_scale_expert
                + out_offsets[:, None] * NUM_BLOCKS
                + (kb_start + kb_offsets)[None, :],
                mask=out_mask[:, None] & kb_valid[None, :],
                other=0.0,
            ).to(tl.float32)  # [BLOCK_OUT, BLOCK_KB]
            quants = tl.load(
                quants_ptr
                + expert * stride_quant_expert
                + out_offsets[:, None] * stride_quant_out
                + kb_start * BLOCK_K
                + wide_k[None, :],
                mask=out_mask[:, None] & flat_valid[None, :],
                other=0.0,
            )  # [BLOCK_OUT, BLOCK_K * BLOCK_KB]
        else:
            scales = tl.load(
                scales_ptr
                + expert * stride_scale_expert
                + out_offsets[:, None] * NUM_BLOCKS
                + (kb_start + kb_offsets)[None, :],
                mask=out_mask[:, None],
                other=0.0,
            ).to(tl.float32)  # [BLOCK_OUT, BLOCK_KB]
            quants = tl.load(
                quants_ptr
                + expert * stride_quant_expert
                + out_offsets[:, None] * stride_quant_out
                + kb_start * BLOCK_K
                + wide_k[None, :],
                mask=out_mask[:, None],
                other=0.0,
            )  # [BLOCK_OUT, BLOCK_K * BLOCK_KB]
        q3 = tl.reshape(quants, (BLOCK_OUT, BLOCK_KB, BLOCK_K))
        weight_tile = tl.reshape(
            q3.to(tl.float32) * scales[:, :, None],
            (BLOCK_OUT, BLOCK_K * BLOCK_KB),
        ).to(tl.bfloat16)
        if NEEDS_KMASK:
            x_tile = tl.load(
                x_ptr
                + tokens[:, None] * stride_x_row
                + kb_start * BLOCK_K
                + wide_k[None, :],
                mask=token_mask[:, None] & flat_valid[None, :],
                other=0.0,
            )
        else:
            x_tile = tl.load(
                x_ptr
                + tokens[:, None] * stride_x_row
                + kb_start * BLOCK_K
                + wide_k[None, :],
                mask=token_mask[:, None],
                other=0.0,
            )
        if x_tile.dtype == tl.float32:
            x_tile_bf16 = x_tile.to(tl.bfloat16)
        else:
            x_tile_bf16 = x_tile
        acc = tl.dot(x_tile_bf16, tl.trans(weight_tile), acc)

    tl.store(
        out_ptr
        + tokens[:, None] * stride_out_token
        + slots[:, None] * stride_out_slot
        + out_offsets[None, :],
        acc,
        mask=token_mask[:, None] & out_mask[None, :],
    )


def q8_grouped_expert_gemm(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scales: torch.Tensor,
    quants: torch.Tensor,
) -> torch.Tensor:
    """Grouped Q8 expert GEMM: ``out[t,s,:] = W[expert_ids[t,s]] @ x[t]``.

    ``x: [T, in]``, ``expert_ids: [T, S]`` int64/int32,
    ``scales: [E, out, in/32]`` FP16, ``quants: [E, out, in/32, 32]`` int8.
    Returns FP32 ``[T, S, out]``.
    """
    _validate_inputs(x, expert_ids, scales, quants)

    num_tokens, in_dim = x.shape
    num_slots = expert_ids.shape[1]
    num_experts, out_dim, num_blocks = scales.shape

    flat_ids = expert_ids.reshape(-1)
    order = torch.argsort(flat_ids, stable=True)
    present, counts = torch.unique_consecutive(
        flat_ids[order], return_counts=True
    )
    offsets = torch.zeros(
        present.numel() + 1,
        device=x.device,
        dtype=torch.int32,
    )
    torch.cumsum(counts.to(torch.int32), dim=0, out=offsets[1:])
    max_count = int(counts.max().item()) if present.numel() else 0

    output = torch.empty(
        (num_tokens, num_slots, out_dim),
        device=x.device,
        dtype=torch.float32,
    )
    if present.numel() == 0:
        return output

    # Token-count dispatch (sweep, RTX 5090): BLOCK_TOKENS=64 measured
    # 1.7-1.8x at T>=512, flat below; baseline config otherwise.
    if num_tokens >= 256:
        block_out, block_tokens, num_warps = 64, 64, 4
    else:
        block_out, block_tokens, num_warps = (
            _BLOCK_OUT,
            _BLOCK_TOKENS,
            _NUM_WARPS,
        )
    grid = (
        present.numel(),
        triton.cdiv(out_dim, block_out),
        triton.cdiv(max_count, block_tokens),
    )
    _q8_grouped_kernel[grid](
        x,
        scales,
        quants,
        present.to(torch.int32),
        offsets,
        order.to(torch.int32),
        output,
        x.stride(0),
        scales.stride(0),
        quants.stride(0),
        quants.stride(1),
        output.stride(0),
        output.stride(1),
        IN_DIM=in_dim,
        OUT_DIM=out_dim,
        NUM_BLOCKS=num_blocks,
        NUM_SLOTS=num_slots,
        BLOCK_OUT=block_out,
        BLOCK_TOKENS=block_tokens,
        BLOCK_K=_BLOCK_K,
        BLOCK_KB=4 if num_blocks % 4 == 0 else 1,
        NEEDS_KMASK=False,
        num_warps=num_warps,
    )
    return output


def _validate_inputs(x, expert_ids, scales, quants, check_id_range=True):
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
    if check_id_range and expert_ids.numel() and (
        int(expert_ids.min().item()) < 0
        or int(expert_ids.max().item()) >= scales.shape[0]
    ):
        raise ValueError("expert_ids out of range")


@triton.jit
def _q8_grouped_staticmeta_kernel(
    x_ptr,
    scales_ptr,
    quants_ptr,
    expert_ids_ptr,
    token_offsets_ptr,
    sorted_idx_ptr,
    out_ptr,
    stride_x_row,
    stride_scale_expert,
    stride_quant_expert,
    stride_quant_out,
    stride_out_token,
    stride_out_slot,
    IN_DIM: tl.constexpr,
    OUT_DIM: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    NUM_TOKEN_BLOCKS_MAX: tl.constexpr,
    GRID_Z: tl.constexpr,
    BLOCK_OUT: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_KB: tl.constexpr,
    NEEDS_KMASK: tl.constexpr,
):
    # Like _q8_grouped_kernel but the token-block axis is a strided loop
    # over a shape-derived bound, so the launch grid is static.
    pid_e = tl.program_id(axis=0)
    pid_o = tl.program_id(axis=1)
    pid_t = tl.program_id(axis=2)

    expert = tl.load(expert_ids_ptr + pid_e)
    group_start = tl.load(token_offsets_ptr + pid_e)
    group_end = tl.load(token_offsets_ptr + pid_e + 1)

    out_offsets = pid_o * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    out_mask = out_offsets < OUT_DIM
    wide_k = tl.arange(0, BLOCK_K * BLOCK_KB)
    kb_offsets = tl.arange(0, BLOCK_KB)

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
            for kb_start in range(0, NUM_BLOCKS, BLOCK_KB):
                if NEEDS_KMASK:
                    kb_valid = (kb_start + kb_offsets) < NUM_BLOCKS
                    flat_valid = (kb_start + wide_k // BLOCK_K) < NUM_BLOCKS
                    scales = tl.load(
                        scales_ptr
                        + expert * stride_scale_expert
                        + out_offsets[:, None] * NUM_BLOCKS
                        + (kb_start + kb_offsets)[None, :],
                        mask=out_mask[:, None] & kb_valid[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    quants = tl.load(
                        quants_ptr
                        + expert * stride_quant_expert
                        + out_offsets[:, None] * stride_quant_out
                        + kb_start * BLOCK_K
                        + wide_k[None, :],
                        mask=out_mask[:, None] & flat_valid[None, :],
                        other=0.0,
                    )
                else:
                    scales = tl.load(
                        scales_ptr
                        + expert * stride_scale_expert
                        + out_offsets[:, None] * NUM_BLOCKS
                        + (kb_start + kb_offsets)[None, :],
                        mask=out_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    quants = tl.load(
                        quants_ptr
                        + expert * stride_quant_expert
                        + out_offsets[:, None] * stride_quant_out
                        + kb_start * BLOCK_K
                        + wide_k[None, :],
                        mask=out_mask[:, None],
                        other=0.0,
                    )
                q3 = tl.reshape(quants, (BLOCK_OUT, BLOCK_KB, BLOCK_K))
                weight_tile = tl.reshape(
                    q3.to(tl.float32) * scales[:, :, None],
                    (BLOCK_OUT, BLOCK_K * BLOCK_KB),
                ).to(tl.bfloat16)
                if NEEDS_KMASK:
                    x_tile = tl.load(
                        x_ptr
                        + tokens[:, None] * stride_x_row
                        + kb_start * BLOCK_K
                        + wide_k[None, :],
                        mask=token_mask[:, None] & flat_valid[None, :],
                        other=0.0,
                    )
                else:
                    x_tile = tl.load(
                        x_ptr
                        + tokens[:, None] * stride_x_row
                        + kb_start * BLOCK_K
                        + wide_k[None, :],
                        mask=token_mask[:, None],
                        other=0.0,
                    )
                if x_tile.dtype == tl.float32:
                    x_tile_bf16 = x_tile.to(tl.bfloat16)
                else:
                    x_tile_bf16 = x_tile
                acc = tl.dot(x_tile_bf16, tl.trans(weight_tile), acc)

            tl.store(
                out_ptr
                + tokens[:, None] * stride_out_token
                + slots[:, None] * stride_out_slot
                + out_offsets[None, :],
                acc,
                mask=token_mask[:, None] & out_mask[None, :],
            )


@triton.jit
def _grouped_count_kernel(ids_ptr, counts_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    ids = tl.load(ids_ptr + offs, mask=mask, other=0).to(tl.int32)
    tl.atomic_add(
        counts_ptr + ids, tl.full([BLOCK], 1, tl.int32), mask=mask
    )


@triton.jit
def _grouped_scatter_kernel(
    ids_ptr, cursors_ptr, order_ptr, n, BLOCK: tl.constexpr
):
    pid = tl.program_id(axis=0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    ids = tl.load(ids_ptr + offs, mask=mask, other=0).to(tl.int32)
    pos = tl.atomic_add(
        cursors_ptr + ids, tl.full([BLOCK], 1, tl.int32), mask=mask
    )
    tl.store(order_ptr + pos, offs, mask=mask)


_EXPERT_IDS_CACHE: dict = {}


def _grouped_metadata(flat_ids, num_experts, device):
    """Counting-sort metadata: (expert_ids_all, offsets, order).

    Replaces argsort + one-hot + cumsum with two atomic Triton
    passes (count, scatter).  Within-group order is unspecified
    (atomic scheduling); grouped GEMM outputs are per-token rows
    whose K-accumulation order does not depend on group position,
    so results are unchanged.  All shapes static (graph-capturable).
    """
    n = flat_ids.numel()
    counts = torch.zeros(num_experts, device=device, dtype=torch.int32)
    offsets = torch.zeros(
        num_experts + 1, device=device, dtype=torch.int32
    )
    order = torch.empty(n, device=device, dtype=torch.int32)
    if n:
        block = 1024
        grid = (triton.cdiv(n, block),)
        _grouped_count_kernel[grid](flat_ids, counts, n, BLOCK=block)
        torch.cumsum(counts, dim=0, out=offsets[1:])
        cursors = offsets[:-1].clone()
        _grouped_scatter_kernel[grid](
            flat_ids, cursors, order, n, BLOCK=block
        )
    key = (num_experts, str(device))
    expert_ids_all = _EXPERT_IDS_CACHE.get(key)
    if expert_ids_all is None:
        expert_ids_all = torch.arange(
            num_experts, device=device, dtype=torch.int32
        )
        _EXPERT_IDS_CACHE[key] = expert_ids_all
    return expert_ids_all, offsets, order


def q8_grouped_expert_gemm_capturable(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    scales: torch.Tensor,
    quants: torch.Tensor,
    grid_z: int = 4,
) -> torch.Tensor:
    """Grouped Q8 expert GEMM with a static-shape launch (graph-safe).

    Same math/output as :func:`q8_grouped_expert_gemm`, but all launch
    metadata is computed with static-shape ops (atomic counting-sort
    for E<=1024, else argsort/one-hot/cumsum) and the grid is
    ``(E, out_blocks, grid_z)`` with
    an in-kernel stride loop over token blocks -- no ``.item()``
    syncs, no data-dependent shapes.  Expert-id range is not checked
    on the host (same contract as the static kernel).  Measured
    (bench_q8_grouped_capturable): 1.11-1.86x the grouped wrapper's
    event time at T=1..2048 -- the static launch also drops the
    wrapper's unique/.item() sync overhead.
    """
    _validate_inputs(x, expert_ids, scales, quants, check_id_range=False)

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

    flat_ids = expert_ids.reshape(-1)
    if num_experts <= 1024:
        expert_ids_all, offsets, order = _grouped_metadata(
            flat_ids, num_experts, x.device
        )
    else:
        order = torch.argsort(flat_ids, stable=True)
        # NOTE: torch.bincount syncs host-side (output sizing) and cannot be
        # captured; one-hot sum has static shapes throughout.
        counts = torch.nn.functional.one_hot(
            flat_ids, num_classes=num_experts
        ).sum(dim=0).to(torch.int32)
        offsets = torch.zeros(
            num_experts + 1, device=x.device, dtype=torch.int32
        )
        torch.cumsum(counts, dim=0, out=offsets[1:])
        expert_ids_all = torch.arange(
            num_experts, device=x.device, dtype=torch.int32
        )
        order = order.to(torch.int32)

    if num_tokens >= 256:
        block_out, block_tokens, num_warps = 64, 64, 4
    else:
        block_out, block_tokens, num_warps = (
            _BLOCK_OUT,
            _BLOCK_TOKENS,
            _NUM_WARPS,
        )
    num_token_blocks_max = triton.cdiv(
        num_tokens * num_slots, block_tokens
    )
    grid_z_actual = max(1, min(grid_z, num_token_blocks_max))
    block_kb = 4 if num_blocks % 4 == 0 else 1
    grid = (
        num_experts,
        triton.cdiv(out_dim, block_out),
        grid_z_actual,
    )
    _q8_grouped_staticmeta_kernel[grid](
        x,
        scales,
        quants,
        expert_ids_all,
        offsets,
        order.to(torch.int32),
        output,
        x.stride(0),
        scales.stride(0),
        quants.stride(0),
        quants.stride(1),
        output.stride(0),
        output.stride(1),
        IN_DIM=in_dim,
        OUT_DIM=out_dim,
        NUM_BLOCKS=num_blocks,
        NUM_SLOTS=num_slots,
        NUM_TOKEN_BLOCKS_MAX=num_token_blocks_max,
        GRID_Z=grid_z_actual,
        BLOCK_OUT=block_out,
        BLOCK_TOKENS=block_tokens,
        BLOCK_K=_BLOCK_K,
        BLOCK_KB=block_kb,
        NEEDS_KMASK=(num_blocks % block_kb != 0),
        num_warps=num_warps,
        num_stages=2,
    )
    return output


__all__ = [
    "q8_grouped_expert_gemm",
    "q8_grouped_expert_gemm_capturable",
]

