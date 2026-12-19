"""Decode attention kernel with relative bias, sink and SWA mask.

One program per (query row, head) streams the KV cache in blocks with
online softmax.  The sink logit initializes the running max/denominator
(``m = sink``, ``l = 1``), relative bias is gathered by distance
(zero past the table extent), and sliding layers mask distances
``>= window``.  Queries are expected already scaled/clipped by the
caller (matching the model port's attention core inputs).
"""

from __future__ import annotations

import math
import os

import torch
import triton
import triton.language as tl

_ALLOWED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)

_BLOCK_S = 256  # Nsight: latency-bound sliding kernel; 2x keys per iteration (45.7 vs 51.6 us)
# Split-KV kernel: 128 keys per iteration (200k: 128/4 warps 0.682 ms vs 256/4
# warps 3.36 ms; wider tiles spill at long depth).
_BLOCK_S_SPLIT = 128
_NUM_WARPS = 4


@triton.jit
def _decode_attention_kernel(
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
    kv_offsets_ptr,
    kv_lens_ptr,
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
    stride_sink_token,
    stride_out_token,
    stride_out_head,
    HEAD_DIM: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    REL_LEN: tl.constexpr,
    EXTENT: tl.constexpr,
    SEQ_LEN: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    KV_Q8: tl.constexpr,
    NB: tl.constexpr,
    NB_STORE: tl.constexpr,
    IS_SLIDING: tl.constexpr,
    WINDOW: tl.constexpr,
    WINDOW_SKIP: tl.constexpr,
    ROUND_BF16: tl.constexpr,
    HAS_KV_OFFSETS: tl.constexpr,
):
    token = tl.program_id(axis=0)
    head = tl.program_id(axis=1)
    kv_head = head // GROUP

    dim_offsets = tl.arange(0, BLOCK_D)
    dim_mask = dim_offsets < HEAD_DIM
    q_pos = tl.load(query_pos_ptr + token)
    sink = tl.load(sink_ptr + token * stride_sink_token + head).to(tl.float32)

    # Batched decode: each token reads its own KV region (per-sequence
    # contiguous slots).  Shifting the base pointers once keeps the rest
    # of the kernel unchanged; masks still use the in-region index.
    kv_base = 0
    kv_len = SEQ_LEN
    if HAS_KV_OFFSETS:
        kv_base = tl.load(kv_offsets_ptr + token)
        kv_len = tl.load(kv_lens_ptr + token)
    k_ptr = k_ptr + kv_base * stride_k_seq
    v_ptr = v_ptr + kv_base * stride_v_seq
    ks_ptr = ks_ptr + kv_base * stride_ks_seq
    vs_ptr = vs_ptr + kv_base * stride_vs_seq
    key_pos_ptr = key_pos_ptr + kv_base

    q_values = tl.load(
        q_ptr
        + token * stride_q_token
        + head * stride_q_head
        + dim_offsets,
        mask=dim_mask,
        other=0.0,
    ).to(tl.float32)

    rel_offsets = tl.arange(0, BLOCK_R)
    rel_values = tl.load(
        rel_ptr
        + token * stride_rel_token
        + head * stride_rel_head
        + rel_offsets,
        mask=rel_offsets < REL_LEN,
        other=0.0,
    ).to(tl.float32)

    running_max = sink
    running_denom = 1.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    score_scale = 1.0 / tl.sqrt(float(HEAD_DIM))

    # Sliding layers: skip KV blocks entirely before the window
    # (computed in-kernel from the query position; graph-safe).
    first_seq = 0
    if IS_SLIDING and WINDOW_SKIP:
        # Only valid when seq index == absolute position (linear KV);
        # ring-buffer readers must pass WINDOW_SKIP=False.
        first_seq = tl.maximum(q_pos - WINDOW + 1, 0)
        first_seq = (first_seq // BLOCK_S) * BLOCK_S

    # Causal end: blocks past the query position are fully masked
    # (distance < 0), so stop there.  Safe for linear and ring buffers
    # (capped at SEQ_LEN).
    seq_end = tl.minimum(kv_len, ((q_pos + BLOCK_S) // BLOCK_S) * BLOCK_S)

    for seq_start in range(first_seq, seq_end, BLOCK_S):
        seq_offsets = seq_start + tl.arange(0, BLOCK_S)
        seq_mask = seq_offsets < kv_len
        key_pos = tl.load(
            key_pos_ptr + seq_offsets, mask=seq_mask, other=0
        )
        distances = q_pos - key_pos
        valid = seq_mask & (distances >= 0)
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
            ).to(tl.float32)

        scores = tl.sum(k_tile * q_values[None, :], axis=1)
        if ROUND_BF16:
            scores = scores.to(tl.bfloat16).to(tl.float32)
        scores = scores * score_scale
        if ROUND_BF16:
            scores = scores.to(tl.bfloat16).to(tl.float32)

        # Bias is zero past the table extent: skip the table
        # load/contraction for blocks entirely beyond it (uniform
        # branch on the block's minimum distance; masked lanes have
        # key_pos=0 and never win the max when a valid lane exists).
        if q_pos - tl.max(key_pos, axis=0) >= EXTENT:
            bias = tl.zeros([BLOCK_S], dtype=tl.float32)
        else:
            bias_idx = tl.clamp(distances, 0, EXTENT - 1)
            table_tile = tl.load(
                table_ptr
                + bias_idx[:, None] * REL_LEN
                + rel_offsets[None, :],
                mask=(distances >= 0)[:, None]
                & (distances < EXTENT)[:, None]
                & seq_mask[:, None]
                & (rel_offsets < REL_LEN)[None, :],
                other=0.0,
            ).to(tl.float32)
            bias = tl.sum(table_tile * rel_values[None, :], axis=1)
            if ROUND_BF16:
                bias = bias.to(tl.bfloat16).to(tl.float32)
        scores = scores + bias
        if ROUND_BF16:
            scores = scores.to(tl.bfloat16).to(tl.float32)
        scores = tl.where(valid, scores, -float("inf"))

        block_max = tl.max(scores, axis=0)
        new_max = tl.maximum(running_max, block_max)
        alpha = tl.exp(running_max - new_max)
        exp_scores = tl.where(
            valid, tl.exp(scores - new_max), 0.0
        )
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
            ).to(tl.float32)
        if ROUND_BF16:
            exp_scores = exp_scores.to(tl.bfloat16).to(tl.float32)
        acc = acc * alpha + tl.sum(
            exp_scores[:, None] * v_tile, axis=0
        )
        running_denom = running_denom * alpha + tl.sum(exp_scores, axis=0)
        running_max = new_max

    context = acc / running_denom
    if ROUND_BF16:
        context = context.to(tl.bfloat16).to(tl.float32)
    tl.store(
        out_ptr
        + token * stride_out_token
        + head * stride_out_head
        + dim_offsets,
        context,
        mask=dim_mask,
    )


@triton.jit
def _decode_attn_split_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    ks_ptr,
    vs_ptr,
    rel_ptr,
    table_ptr,
    query_pos_ptr,
    key_pos_ptr,
    part_acc_ptr,
    part_m_ptr,
    part_l_ptr,
    kv_offsets_ptr,
    kv_lens_ptr,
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
    stride_pa_split,
    stride_pa_token,
    stride_pa_head,
    stride_pm_split,
    stride_pm_token,
    HEAD_DIM: tl.constexpr,
    SEQ_LEN: tl.constexpr,
    SPLITS: tl.constexpr,
    GROUP: tl.constexpr,
    REL_LEN: tl.constexpr,
    EXTENT: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_G: tl.constexpr,
    IS_SLIDING: tl.constexpr,
    WINDOW: tl.constexpr,
    WINDOW_SKIP: tl.constexpr,
    ROUND_BF16: tl.constexpr,
    KV_Q8: tl.constexpr,
    NB: tl.constexpr,
    NB_STORE: tl.constexpr,
    HAS_KV_OFFSETS: tl.constexpr,
):
    # One program per (token, kv_head, split): the GROUP query heads of
    # this kv_head share each loaded K/V tile.  Partials carry no sink
    # term (m=-FLT_MAX, l=0 init); the combine kernel merges them with
    # the sink.  Invalid score lanes use the finite -FLT_MAX sentinel
    # (not -inf) so all-invalid blocks cannot produce NaN alphas.
    token = tl.program_id(axis=0)
    kv_split = tl.program_id(axis=1)
    kv_head = kv_split // SPLITS
    split = kv_split % SPLITS

    dim_offsets = tl.arange(0, BLOCK_D)
    dim_mask = dim_offsets < HEAD_DIM
    grp_offsets = tl.arange(0, BLOCK_G)
    grp_mask = grp_offsets < GROUP
    head_offsets = kv_head * GROUP + grp_offsets

    # Batched decode: shift the KV/position base to this token's region.
    kv_base = 0
    kv_len = SEQ_LEN
    if HAS_KV_OFFSETS:
        kv_base = tl.load(kv_offsets_ptr + token)
        kv_len = tl.load(kv_lens_ptr + token)
    k_ptr = k_ptr + kv_base * stride_k_seq
    v_ptr = v_ptr + kv_base * stride_v_seq
    ks_ptr = ks_ptr + kv_base * stride_ks_seq
    vs_ptr = vs_ptr + kv_base * stride_vs_seq
    key_pos_ptr = key_pos_ptr + kv_base

    q_pos = tl.load(query_pos_ptr + token)
    q_values = tl.load(
        q_ptr
        + token * stride_q_token
        + head_offsets[:, None] * stride_q_head
        + dim_offsets[None, :],
        mask=grp_mask[:, None] & dim_mask[None, :],
        other=0.0,
    ).to(tl.float32)  # [BLOCK_G, BLOCK_D]
    rel_offsets = tl.arange(0, BLOCK_R)
    rel_values = tl.load(
        rel_ptr
        + token * stride_rel_token
        + head_offsets[:, None] * stride_rel_head
        + rel_offsets[None, :],
        mask=grp_mask[:, None] & (rel_offsets < REL_LEN)[None, :],
        other=0.0,
    ).to(tl.float32)  # [BLOCK_G, BLOCK_R]

    split_len = (kv_len + SPLITS - 1) // SPLITS
    slice_start = split * split_len
    slice_end = tl.minimum(slice_start + split_len, kv_len)
    causal_end = tl.minimum(
        kv_len, ((q_pos + BLOCK_S) // BLOCK_S) * BLOCK_S
    )
    seq_end = tl.minimum(slice_end, causal_end)
    first_seq = slice_start
    if IS_SLIDING and WINDOW_SKIP:
        wf = tl.maximum(q_pos - WINDOW + 1, 0)
        wf = (wf // BLOCK_S) * BLOCK_S
        first_seq = tl.maximum(slice_start, wf)

    running_max = tl.full([BLOCK_G], -3.4028235e38, dtype=tl.float32)
    running_denom = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, BLOCK_D], dtype=tl.float32)
    score_scale = 1.0 / tl.sqrt(float(HEAD_DIM))

    for seq_start in range(first_seq, seq_end, BLOCK_S):
        seq_offsets = seq_start + tl.arange(0, BLOCK_S)
        seq_mask = (
            (seq_offsets < kv_len)
            & (seq_offsets < slice_end)
            & (seq_offsets >= slice_start)
        )
        key_pos = tl.load(
            key_pos_ptr + seq_offsets, mask=seq_mask, other=0
        )
        distances = q_pos - key_pos
        valid = seq_mask & (distances >= 0)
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
            ).to(tl.float32)

        # Relative bias for all group heads at once: [BLOCK_S, BLOCK_G].
        if q_pos - tl.max(key_pos, axis=0) >= EXTENT:
            bias_t = tl.zeros([BLOCK_S, BLOCK_G], dtype=tl.float32)
        else:
            bias_idx = tl.clamp(distances, 0, EXTENT - 1)
            table_tile = tl.load(
                table_ptr
                + bias_idx[:, None] * REL_LEN
                + rel_offsets[None, :],
                mask=(distances >= 0)[:, None]
                & (distances < EXTENT)[:, None]
                & seq_mask[:, None]
                & (rel_offsets < REL_LEN)[None, :],
                other=0.0,
            ).to(tl.float32)
            bias_t = tl.sum(
                table_tile[:, None, :] * rel_values[None, :, :], axis=2
            )
            if ROUND_BF16:
                bias_t = bias_t.to(tl.bfloat16).to(tl.float32)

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
            ).to(tl.float32)

        for g in tl.static_range(BLOCK_G):
            is_g = grp_offsets == g
            q_g = tl.sum(
                tl.where(is_g[:, None], q_values, 0.0), axis=0
            )
            scores = tl.sum(k_tile * q_g[None, :], axis=1)
            if ROUND_BF16:
                scores = scores.to(tl.bfloat16).to(tl.float32)
            scores = scores * score_scale
            if ROUND_BF16:
                scores = scores.to(tl.bfloat16).to(tl.float32)
            bias_g = tl.sum(
                tl.where(is_g[None, :], bias_t, 0.0), axis=1
            )
            scores = scores + bias_g
            if ROUND_BF16:
                scores = scores.to(tl.bfloat16).to(tl.float32)
            scores = tl.where(valid, scores, -3.4028235e38)

            m_g = tl.sum(tl.where(is_g, running_max, 0.0), axis=0)
            l_g = tl.sum(tl.where(is_g, running_denom, 0.0), axis=0)
            acc_g = tl.sum(
                tl.where(is_g[:, None], acc, 0.0), axis=0
            )
            block_max = tl.max(scores, axis=0)
            new_max = tl.maximum(m_g, block_max)
            alpha = tl.exp(m_g - new_max)
            exp_scores = tl.where(
                valid, tl.exp(scores - new_max), 0.0
            )
            if ROUND_BF16:
                exp_scores = exp_scores.to(tl.bfloat16).to(tl.float32)
            new_acc_g = acc_g * alpha + tl.sum(
                exp_scores[:, None] * v_tile, axis=0
            )
            new_l_g = l_g * alpha + tl.sum(exp_scores, axis=0)
            acc = tl.where(is_g[:, None], new_acc_g[None, :], acc)
            running_denom = tl.where(is_g, new_l_g, running_denom)
            running_max = tl.where(is_g, new_max, running_max)

    tl.store(
        part_acc_ptr
        + split * stride_pa_split
        + token * stride_pa_token
        + head_offsets[:, None] * stride_pa_head
        + dim_offsets[None, :],
        acc,
        mask=grp_mask[:, None] & dim_mask[None, :],
    )
    tl.store(
        part_m_ptr
        + split * stride_pm_split
        + token * stride_pm_token
        + head_offsets,
        running_max,
        mask=grp_mask,
    )
    tl.store(
        part_l_ptr
        + split * stride_pm_split
        + token * stride_pm_token
        + head_offsets,
        running_denom,
        mask=grp_mask,
    )


@triton.jit
def _decode_attn_combine_kernel(
    part_acc_ptr,
    part_m_ptr,
    part_l_ptr,
    sink_ptr,
    out_ptr,
    stride_pa_split,
    stride_pa_token,
    stride_pa_head,
    stride_pm_split,
    stride_pm_token,
    stride_sink_token,
    stride_out_token,
    stride_out_head,
    HEAD_DIM: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ROUND_BF16: tl.constexpr,
):
    token = tl.program_id(axis=0)
    head = tl.program_id(axis=1)
    dim_offsets = tl.arange(0, BLOCK_D)
    dim_mask = dim_offsets < HEAD_DIM

    running_max = tl.load(
        sink_ptr + token * stride_sink_token + head
    ).to(tl.float32)
    running_denom = 1.0
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for s in tl.static_range(SPLITS):
        base_m = part_m_ptr + s * stride_pm_split + token * stride_pm_token
        m_s = tl.load(base_m + head).to(tl.float32)
        l_s = tl.load(part_l_ptr + s * stride_pm_split + token * stride_pm_token + head).to(tl.float32)
        acc_s = tl.load(
            part_acc_ptr
            + s * stride_pa_split
            + token * stride_pa_token
            + head * stride_pa_head
            + dim_offsets,
            mask=dim_mask,
            other=0.0,
        ).to(tl.float32)
        new_max = tl.maximum(running_max, m_s)
        alpha = tl.exp(running_max - new_max)
        w = tl.exp(m_s - new_max)
        running_denom = running_denom * alpha + w * l_s
        acc = acc * alpha + w * acc_s
        running_max = new_max

    context = acc / running_denom
    if ROUND_BF16:
        context = context.to(tl.bfloat16).to(tl.float32)
    tl.store(
        out_ptr
        + token * stride_out_token
        + head * stride_out_head
        + dim_offsets,
        context,
        mask=dim_mask,
    )


def decode_attention(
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
    window_skip: bool = True,
    key_scales: torch.Tensor | None = None,
    value_scales: torch.Tensor | None = None,
    kv_splits: int | None = None,
    kv_offsets: torch.Tensor | None = None,
    kv_lens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attention for query rows against a KV cache (one slot).

    ``q: [T, heads, dim]``, ``keys/values: [kv_heads, S, dim]``,
    ``rel: [T, heads, rel_len]``, ``rel_table: [extent, rel_len]``,
    ``sink: [T, heads]``, integer position tensors ``[T]``/``[S]``.
    Returns context ``[T, heads, dim]`` in ``q``'s dtype.

    With ``key_scales``/``value_scales`` ([kv_heads, S, ceil(dim/32)]),
    ``keys``/``values`` are int8 Q8_0 quants dequantized in-kernel
    (see ``kernels.kv_q8``); head_dim must be >= 32.

    ``kv_offsets`` (int64 ``[T]``): per-token row offset into the KV
    storage -- batched decode where each sequence owns a contiguous
    region (``key_positions`` is then indexed by the same offset).

    ``kv_splits=None`` (default) auto-selects split-KV (Flash-Decoding
    style, GQA-packed) for long sequences; ``kv_splits=1`` forces the
    legacy per-head kernel bit-for-bit.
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
    if kv_offsets is not None:
        if kv_offsets.dtype != torch.int64 or tuple(
            kv_offsets.shape
        ) != (num_tokens,):
            raise ValueError("kv_offsets must be int64 [num_tokens]")
        if kv_offsets.device != q.device:
            raise ValueError("kv_offsets must be on q's device")
        if kv_lens is None or tuple(kv_lens.shape) != (num_tokens,):
            raise ValueError("kv_lens [num_tokens] is required with kv_offsets")

    splits = _resolve_splits(kv_splits, seq_len, sliding=sliding)
    if splits > 1:
        return _decode_attention_split(
            q, keys, values, rel, rel_table, sink,
            query_positions, key_positions,
            sliding=sliding, window=window, rounding=rounding,
            window_skip=window_skip,
            key_scales=key_scales, value_scales=value_scales,
            splits=splits, kv_q8=kv_q8, kv_offsets=kv_offsets,
            kv_lens=kv_lens,
        )

    output = torch.empty_like(q)
    grid = (num_tokens, num_heads)
    _decode_attention_kernel[grid](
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
        kv_offsets if kv_offsets is not None else keys,
        kv_lens if kv_lens is not None else keys,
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
        sink.stride(0),
        output.stride(0),
        output.stride(1),
        HEAD_DIM=head_dim,
        NUM_HEADS=num_heads,
        GROUP=num_heads // keys.shape[0],
        REL_LEN=rel.shape[2],
        EXTENT=rel_table.shape[0],
        SEQ_LEN=seq_len,
        BLOCK_S=_BLOCK_S,
        BLOCK_D=block_d,
        BLOCK_R=triton.next_power_of_2(rel.shape[2]),
        KV_Q8=kv_q8,
        NB=block_d // 32,
        NB_STORE=(head_dim + 31) // 32,
        IS_SLIDING=sliding,
        WINDOW=int(window),
        WINDOW_SKIP=bool(window_skip),
        ROUND_BF16=rounding == "bf16",
        HAS_KV_OFFSETS=kv_offsets is not None,
        num_warps=_NUM_WARPS,
    )
    return output


def _resolve_splits(kv_splits, seq_len: int, sliding: bool = False) -> int:
    """Auto split-KV count by sequence length (1 = legacy kernel).

    Sliding visits always stay at 1: they read at most the window
    (1024) keys, so split-K only adds overhead.  A lower threshold
    for full visits was measured better on a single visit (8 splits
    at 4096: 90 vs 146 us) but applying it to all visits regressed
    the engine (24.3 vs 14.0 ms/token); this variant is full-only.
    """
    if kv_splits is not None:
        if isinstance(kv_splits, bool) or not isinstance(kv_splits, int):
            raise TypeError("kv_splits must be an int or None")
        if kv_splits < 1:
            raise ValueError("kv_splits must be >= 1")
        return kv_splits
    if sliding:
        return 1
    if seq_len < int(os.environ.get("INK2_SPLIT_MIN_SEQ", "16385")):
        return 1
    # One 4096-key slice per split measured 1.4-1.8x faster than the
    # old 8192 at every depth (RTX 5090, Q8 KV, BLOCK_S=128, 4 warps):
    # 20k 4->8 splits 0.332 -> 0.182 ms, 50k 8->16 0.411 -> 0.233,
    # 100k 16->32 0.412 -> 0.289.
    needed = (seq_len + 4095) // 4096
    splits = int(os.environ.get("INK2_SPLIT_BASE", "1"))
    while splits < needed:
        splits *= 2
    return min(splits, 32)


def _decode_attention_split(
    q, keys, values, rel, rel_table, sink,
    query_positions, key_positions,
    *, sliding, window, rounding, window_skip,
    key_scales, value_scales, splits, kv_q8, kv_offsets=None,
    kv_lens=None,
):
    """GQA-packed split-KV decode attention (see kernel docstrings)."""
    num_tokens, num_heads, head_dim = q.shape
    seq_len = keys.shape[1]
    kv_heads = keys.shape[0]
    group = num_heads // kv_heads
    block_d = triton.next_power_of_2(head_dim)
    block_g = triton.next_power_of_2(group)

    part_acc = torch.empty(
        (splits, num_tokens, num_heads, head_dim),
        device=q.device, dtype=torch.float32,
    )
    part_m = torch.empty(
        (splits, num_tokens, num_heads), device=q.device, dtype=torch.float32
    )
    part_l = torch.empty_like(part_m)
    _decode_attn_split_kernel[(num_tokens, kv_heads * splits)](
        q, keys, values,
        key_scales if kv_q8 else keys,
        value_scales if kv_q8 else values,
        rel, rel_table, query_positions, key_positions,
        part_acc, part_m, part_l,
        kv_offsets if kv_offsets is not None else keys,
        kv_lens if kv_lens is not None else keys,
        q.stride(0), q.stride(1),
        keys.stride(0), keys.stride(1),
        values.stride(0), values.stride(1),
        key_scales.stride(0) if kv_q8 else 0,
        key_scales.stride(1) if kv_q8 else 0,
        value_scales.stride(0) if kv_q8 else 0,
        value_scales.stride(1) if kv_q8 else 0,
        rel.stride(0), rel.stride(1),
        part_acc.stride(0), part_acc.stride(1), part_acc.stride(2),
        part_m.stride(0), part_m.stride(1),
        HEAD_DIM=head_dim, SEQ_LEN=seq_len, SPLITS=splits,
        GROUP=group, REL_LEN=rel.shape[2], EXTENT=rel_table.shape[0],
        BLOCK_S=_BLOCK_S_SPLIT, BLOCK_D=block_d,
        BLOCK_R=triton.next_power_of_2(rel.shape[2]),
        BLOCK_G=block_g,
        IS_SLIDING=sliding, WINDOW=int(window),
        WINDOW_SKIP=bool(window_skip),
        ROUND_BF16=rounding == "bf16",
        KV_Q8=kv_q8, NB=block_d // 32, NB_STORE=(head_dim + 31) // 32,
        HAS_KV_OFFSETS=kv_offsets is not None,
        num_warps=_NUM_WARPS,
    )
    output = torch.empty_like(q)
    _decode_attn_combine_kernel[(num_tokens, num_heads)](
        part_acc, part_m, part_l, sink, output,
        part_acc.stride(0), part_acc.stride(1), part_acc.stride(2),
        part_m.stride(0), part_m.stride(1),
        sink.stride(0), output.stride(0), output.stride(1),
        HEAD_DIM=head_dim, SPLITS=splits, BLOCK_D=block_d,
        ROUND_BF16=rounding == "bf16",
        num_warps=_NUM_WARPS,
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
        if tensor.device != q.device if isinstance(q, torch.Tensor) else False:
            raise ValueError("all tensors must be on the same device")

    if q.ndim != 3:
        raise ValueError("q must have shape [T, heads, dim]")
    if q.dtype not in _ALLOWED_DTYPES:
        raise TypeError(f"q must use FP16/BF16/FP32, received {q.dtype}")
    num_tokens, num_heads, head_dim = q.shape
    if num_heads % 2 != 0:
        raise ValueError("num heads must be even for GQA grouping check")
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


__all__ = ["decode_attention"]
