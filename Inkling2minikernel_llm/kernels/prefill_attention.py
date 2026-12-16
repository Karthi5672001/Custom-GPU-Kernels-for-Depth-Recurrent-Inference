"""Batched (prefill) flash-style attention kernel.

One program per (query block, head) streams KV in blocks with online
softmax and ``tl.dot`` scores/accumulation -- vs ``decode_attention``
(one program per query row, elementwise FMA, streams the whole cache
for every row).  Semantics match the port's batched attention core:
sink logit seeds the online softmax (``m = sink``, ``l = 1``),
relative bias gathered by distance (zero past the table extent),
causal mask from absolute positions, sliding layers mask distances
``>= window`` (and skip KV blocks entirely before the window), and
bf16 rounding mode reproduces the port's distinct roundings of the
raw qk product, scaled scores, bias, summed scores, exp weights and
context.  Queries are expected pre-scaled/clipped by the caller.
Sliding layers still scan from the first KV block (a window
start-block skip would need a host-side position->index search).

Grid is ``(cdiv(T, BLOCK_Q), heads)``; shapes are static per launch.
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

_BLOCK_Q = 16
_BLOCK_S = 32
_BLOCK_RCHUNK = 16
# Fallback launch config for head_dim > 128 (stages=3 exceeds shared
# memory there).  For head_dim <= 128 (the model: 128) the wrapper
# uses warps=4/stages=3, swept at T=512, seq 512/8192/65536 (bf16):
# ~25% faster at depth, neutral shallow.  Larger BLOCK_Q/BLOCK_S
# lose at every depth (register pressure; L2 already absorbs
# cross-query-block KV reuse) - do not re-tune by intuition.
_NUM_WARPS = 8
_NUM_STAGES = 2


@triton.jit
def _prefill_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    ks_ptr,
    vs_ptr,
    rel_ptr,
    table_ptr,
    sink_ptr,
    query_pos_ptr,
    key_pos_ptr,
    out_ptr,
    stride_q_token,
    stride_q_head,
    stride_k_kv,
    stride_k_seq,
    stride_v_kv,
    stride_v_seq,
    stride_ks_kv,
    stride_ks_seq,
    stride_vs_kv,
    stride_vs_seq,
    stride_rel_token,
    stride_rel_head,
    stride_table_row,
    stride_sink_token,
    stride_out_token,
    stride_out_head,
    HEAD_DIM: tl.constexpr,
    SEQ_START: tl.constexpr,
    NUM_TOKENS: tl.constexpr,
    GROUP: tl.constexpr,
    REL_LEN: tl.constexpr,
    EXTENT: tl.constexpr,
    SEQ_LEN: tl.constexpr,
    IS_SLIDING: tl.constexpr,
    WINDOW: tl.constexpr,
    ROUND_BF16: tl.constexpr,
    KV_Q8: tl.constexpr,
    NB: tl.constexpr,
    NB_STORE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_RCHUNK: tl.constexpr,
):
    q_block = tl.program_id(axis=0)
    head = tl.program_id(axis=1)
    kv_head = head // GROUP

    token_offsets = q_block * BLOCK_Q + tl.arange(0, BLOCK_Q)
    token_mask = token_offsets < NUM_TOKENS
    dim_offsets = tl.arange(0, BLOCK_D)
    dim_mask = dim_offsets < HEAD_DIM

    q_pos = tl.load(
        query_pos_ptr + token_offsets, mask=token_mask, other=0
    )
    sink = tl.load(
        sink_ptr + token_offsets * stride_sink_token + head,
        mask=token_mask,
        other=0.0,
    ).to(tl.float32)

    q_tile = tl.load(
        q_ptr
        + token_offsets[:, None] * stride_q_token
        + head * stride_q_head
        + dim_offsets[None, :],
        mask=token_mask[:, None] & dim_mask[None, :],
        other=0.0,
    ).to(tl.float32)  # [BLOCK_Q, BLOCK_D]

    running_max = sink
    running_denom = tl.full([BLOCK_Q], 1.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_Q, BLOCK_D], dtype=tl.float32)
    score_scale = 1.0 / tl.sqrt(float(HEAD_DIM))

    # NOTE: no window start-block skip: key_positions are absolute
    # positions while seq offsets are array indices, so a position
    # threshold cannot be mapped to a loop start without a host-side
    # search (kept simple/correct; masking handles the window).
    # Causal end IS safe in-kernel: blocks past the block's max query
    # position are fully masked for linear buffers, and capping at
    # SEQ_LEN makes it a no-op for ring buffers.  This keeps large
    # max_len caps (e.g. 100k) from slowing short-context prefills.
    max_qpos = tl.max(tl.where(token_mask, q_pos, -1), axis=0)
    seq_end = tl.minimum(
        SEQ_LEN, ((max_qpos + BLOCK_S) // BLOCK_S) * BLOCK_S
    )
    for seq_start in range(SEQ_START, seq_end, BLOCK_S):
        seq_offsets = seq_start + tl.arange(0, BLOCK_S)
        seq_mask = seq_offsets < SEQ_LEN
        key_pos = tl.load(
            key_pos_ptr + seq_offsets, mask=seq_mask, other=0
        )
        distances = q_pos[:, None] - key_pos[None, :]
        valid = (
            seq_mask[None, :]
            & token_mask[:, None]
            & (distances >= 0)
        )
        if IS_SLIDING:
            valid = valid & (distances < WINDOW)

        if KV_Q8:
            blk_offsets = tl.arange(0, NB)
            kq = tl.load(
                k_ptr
                + kv_head * stride_k_kv
                + seq_offsets[:, None] * stride_k_seq
                + dim_offsets[None, :],
                mask=seq_mask[:, None] & dim_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            ks = tl.load(
                ks_ptr
                + kv_head * stride_ks_kv
                + seq_offsets[:, None] * stride_ks_seq
                + blk_offsets[None, :],
                mask=seq_mask[:, None] & (blk_offsets < NB_STORE)[None, :],
                other=0.0,
            ).to(tl.float32)
            k_tile = tl.reshape(
                tl.reshape(kq, (BLOCK_S, NB, 32)) * ks[:, :, None],
                (BLOCK_S, BLOCK_D),
            )
        else:
            k_tile = tl.load(
                k_ptr
                + kv_head * stride_k_kv
                + seq_offsets[:, None] * stride_k_seq
                + dim_offsets[None, :],
                mask=seq_mask[:, None] & dim_mask[None, :],
                other=0.0,
            ).to(tl.float32)  # [BLOCK_S, BLOCK_D]

        if ROUND_BF16:
            scores = tl.dot(
                q_tile.to(tl.bfloat16), tl.trans(k_tile.to(tl.bfloat16))
            )
            scores = scores.to(tl.bfloat16).to(tl.float32)
            scores = scores * score_scale
            scores = scores.to(tl.bfloat16).to(tl.float32)
        else:
            scores = tl.dot(
                q_tile, tl.trans(k_tile), input_precision="ieee"
            )
            scores = scores * score_scale

        # Relative bias: sum over rel_len chunks of table[dist] * rel.
        # Zero past the table extent: skip the whole contraction for
        # blocks whose minimum distance reaches it (at long context
        # >99% of blocks; masked query lanes load q_pos=0, which can
        # only disable the skip for the final partial query block).
        bias_idx = tl.clamp(distances, 0, EXTENT - 1)
        bias_valid = (
            (distances >= 0) & (distances < EXTENT) & seq_mask[None, :]
        )
        bias = tl.zeros([BLOCK_Q, BLOCK_S], dtype=tl.float32)
        if tl.min(q_pos) - tl.max(key_pos, axis=0) < EXTENT:
            for rel_start in range(0, REL_LEN, BLOCK_RCHUNK):
                rel_offsets = rel_start + tl.arange(0, BLOCK_RCHUNK)
                rel_mask = rel_offsets < REL_LEN
                rel_chunk = tl.load(
                    rel_ptr
                    + token_offsets[:, None] * stride_rel_token
                    + head * stride_rel_head
                    + rel_offsets[None, :],
                    mask=token_mask[:, None] & rel_mask[None, :],
                    other=0.0,
                ).to(tl.float32)  # [BLOCK_Q, BLOCK_RCHUNK]
                table_tile = tl.load(
                    table_ptr
                    + bias_idx[:, :, None] * stride_table_row
                    + rel_offsets[None, None, :],
                    mask=bias_valid[:, :, None] & rel_mask[None, None, :],
                    other=0.0,
                ).to(tl.float32)  # [BLOCK_Q, BLOCK_S, BLOCK_RCHUNK]
                bias += tl.sum(
                    table_tile * rel_chunk[:, None, :], axis=2
                )
        if ROUND_BF16:
            bias = bias.to(tl.bfloat16).to(tl.float32)
        scores = scores + bias
        if ROUND_BF16:
            scores = scores.to(tl.bfloat16).to(tl.float32)
        scores = tl.where(valid, scores, -float("inf"))

        block_max = tl.max(scores, axis=1)
        new_max = tl.maximum(running_max, block_max)
        alpha = tl.exp(running_max - new_max)
        exp_scores = tl.where(valid, tl.exp(scores - new_max[:, None]), 0.0)

        if KV_Q8:
            blk_offsets = tl.arange(0, NB)
            vq = tl.load(
                v_ptr
                + kv_head * stride_v_kv
                + seq_offsets[:, None] * stride_v_seq
                + dim_offsets[None, :],
                mask=seq_mask[:, None] & dim_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            vs = tl.load(
                vs_ptr
                + kv_head * stride_vs_kv
                + seq_offsets[:, None] * stride_vs_seq
                + blk_offsets[None, :],
                mask=seq_mask[:, None] & (blk_offsets < NB_STORE)[None, :],
                other=0.0,
            ).to(tl.float32)
            v_tile = tl.reshape(
                tl.reshape(vq, (BLOCK_S, NB, 32)) * vs[:, :, None],
                (BLOCK_S, BLOCK_D),
            )
        else:
            v_tile = tl.load(
                v_ptr
                + kv_head * stride_v_kv
                + seq_offsets[:, None] * stride_v_seq
                + dim_offsets[None, :],
                mask=seq_mask[:, None] & dim_mask[None, :],
                other=0.0,
            ).to(tl.float32)  # [BLOCK_S, BLOCK_D]

        if ROUND_BF16:
            exp_scores = exp_scores.to(tl.bfloat16).to(tl.float32)
            acc = acc * alpha[:, None] + tl.dot(
                exp_scores.to(tl.bfloat16), v_tile.to(tl.bfloat16)
            )
        else:
            acc = acc * alpha[:, None] + tl.dot(
                exp_scores, v_tile, input_precision="ieee"
            )
        running_denom = running_denom * alpha + tl.sum(exp_scores, axis=1)
        running_max = new_max

    context = acc / running_denom[:, None]
    if ROUND_BF16:
        context = context.to(tl.bfloat16).to(tl.float32)
    tl.store(
        out_ptr
        + token_offsets[:, None] * stride_out_token
        + head * stride_out_head
        + dim_offsets[None, :],
        context,
        mask=token_mask[:, None] & dim_mask[None, :],
    )


def prefill_attention(
    q: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    rel: torch.Tensor,
    rel_table: torch.Tensor,
    sink: torch.Tensor,
    query_positions: torch.Tensor,
    key_positions: torch.Tensor,
    *,
    sliding: bool = True,
    window: int = 1024,
    rounding: str = "fp32",
    skip_window_blocks: bool = False,
    key_scales: torch.Tensor | None = None,
    value_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Flash-style batched attention for prefill chunks (one slot).

    Same argument/output contract as ``decode_attention.decode_attention``
    (``q: [T, heads, dim]`` etc.); prefer it when T is large.
    """
    if rounding not in ("fp32", "bf16"):
        raise ValueError(
            f"rounding must be 'fp32' or 'bf16', received {rounding!r}"
        )
    kv_q8 = key_scales is not None or value_scales is not None
    if kv_q8 and (key_scales is None or value_scales is None):
        raise ValueError("key_scales and value_scales must be given together")
    if kv_q8 and q.shape[2] < 32:
        raise ValueError("Q8 KV requires head_dim >= 32")
    _validate_inputs(
        q, keys, values, rel, rel_table, sink,
        query_positions, key_positions, window, kv_q8=kv_q8,
    )
    if kv_q8:
        _validate_scales(key_scales, "key_scales", keys)
        _validate_scales(value_scales, "value_scales", values)

    num_tokens, num_heads, head_dim = q.shape
    seq_len = keys.shape[1]
    block_d = triton.next_power_of_2(head_dim)
    if head_dim <= 128:
        num_warps, num_stages = 4, 3
    else:
        num_warps, num_stages = _NUM_WARPS, _NUM_STAGES

    seq_start = 0
    if skip_window_blocks and sliding:
        # Host-side search (syncs; eager prefill only, not for graphs):
        # first KV block that can contain keys >= min_qpos-window+1.
        kpos_cpu = key_positions.detach().cpu()
        if bool((kpos_cpu[1:] >= kpos_cpu[:-1]).all()):
            qpos_min = int(query_positions.detach().cpu().min().item())
            threshold = qpos_min - int(window) + 1
            start_idx = int(
                torch.searchsorted(kpos_cpu, torch.tensor(threshold)).item()
            )
            seq_start = (start_idx // _BLOCK_S) * _BLOCK_S

    output = torch.empty_like(q)
    grid = (
        triton.cdiv(num_tokens, _BLOCK_Q),
        num_heads,
    )
    _prefill_attention_kernel[grid](
        q,
        keys,
        values,
        key_scales if kv_q8 else keys,
        value_scales if kv_q8 else values,
        rel,
        rel_table,
        sink,
        query_positions,
        key_positions,
        output,
        q.stride(0),
        q.stride(1),
        keys.stride(0),
        keys.stride(1),
        values.stride(0),
        values.stride(1),
        key_scales.stride(0) if kv_q8 else 0,
        key_scales.stride(1) if kv_q8 else 0,
        value_scales.stride(0) if kv_q8 else 0,
        value_scales.stride(1) if kv_q8 else 0,
        rel.stride(0),
        rel.stride(1),
        rel_table.stride(0),
        sink.stride(0),
        output.stride(0),
        output.stride(1),
        HEAD_DIM=head_dim,
        SEQ_START=seq_start,
        GROUP=num_heads // keys.shape[0],
        REL_LEN=rel.shape[2],
        EXTENT=rel_table.shape[0],
        SEQ_LEN=seq_len,
        IS_SLIDING=sliding,
        WINDOW=int(window),
        ROUND_BF16=rounding == "bf16",
        KV_Q8=kv_q8,
        NB=block_d // 32,
        NB_STORE=(head_dim + 31) // 32,
        BLOCK_Q=_BLOCK_Q,
        BLOCK_S=_BLOCK_S,
        BLOCK_D=block_d,
        BLOCK_RCHUNK=_BLOCK_RCHUNK,
        num_warps=num_warps,
        num_stages=num_stages,
        NUM_TOKENS=num_tokens,
    )
    return output


def _validate_scales(scales, name, quants):
    if not isinstance(scales, torch.Tensor) or not scales.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    if scales.dtype not in (torch.float32, torch.float16):
        raise TypeError(f"{name} must be FP32/FP16, received {scales.dtype}")
    if scales.ndim != 3 or scales.shape[0] != quants.shape[0] \
            or scales.shape[1] != quants.shape[1] \
            or scales.shape[2] != (quants.shape[2] + 31) // 32:
        raise ValueError(
            f"{name} must have shape [kv_heads, S, ceil(dim/32)] matching quants"
        )


def _validate_inputs(
    q, keys, values, rel, rel_table, sink, qpos, kpos, window, kv_q8=False
):
    tensors = {
        "q": q,
        "keys": keys,
        "values": values,
        "rel": rel,
        "rel_table": rel_table,
        "sink": sink,
        "query_positions": qpos,
        "key_positions": kpos,
    }
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor")
        if isinstance(q, torch.Tensor) and tensor.device != q.device:
            raise ValueError("all tensors must be on the same device")

    if q.ndim != 3:
        raise ValueError("q must have shape [T, heads, dim]")
    if q.dtype not in _ALLOWED_DTYPES:
        raise TypeError(f"q must use FP16/BF16/FP32, received {q.dtype}")
    num_tokens, num_heads, head_dim = q.shape
    if keys.ndim != 3 or values.shape != keys.shape:
        raise ValueError("keys/values must have shape [kv_heads, S, dim]")
    if keys.shape[1] <= 0:
        raise ValueError("cache sequence length must be positive")
    if keys.shape[2] != head_dim:
        raise ValueError("keys dim must match q dim")
    if num_heads % keys.shape[0] != 0:
        raise ValueError("heads must be divisible by kv heads")
    if rel.ndim != 3 or rel.shape[:2] != (num_tokens, num_heads):
        raise ValueError("rel must have shape [T, heads, rel_len]")
    if rel_table.ndim != 2 or rel_table.shape[1] != rel.shape[2]:
        raise ValueError("rel_table must have shape [extent, rel_len]")
    if tuple(sink.shape) != (num_tokens, num_heads):
        raise ValueError("sink must have shape [T, heads]")
    if tuple(qpos.shape) != (num_tokens,):
        raise ValueError("query_positions must have shape [T]")
    if tuple(kpos.shape) != (keys.shape[1],):
        raise ValueError("key_positions must have shape [S]")
    if window <= 0:
        raise ValueError("window must be positive")
    if kv_q8:
        for name in ("keys", "values"):
            if tensors[name].dtype != torch.int8:
                raise TypeError(f"{name} must be int8 quants in Q8 KV mode")
        dtype_names = ("rel", "rel_table", "sink")
    else:
        dtype_names = ("keys", "values", "rel", "rel_table", "sink")
    for name in dtype_names:
        tensor = tensors[name]
        if tensor.dtype != q.dtype:
            raise TypeError(f"{name} must use the same dtype as q")


__all__ = ["prefill_attention"]
