"""Fused cross-pass read + Q/K/V gate down projection (Milestone 20).

One program per token computes, without materialising the messages or
the normalised sources:

1. B2/B3 inverse-RMS and all eight cross-pass scores (stable softmax);
2. the current-mix inverse-RMS;
3. each Q/K/V message's inverse-RMS by streaming the mixture;
4. ``z_s = P_s [x_hat; m_hat_s]`` for s in {Q, K, V} in FP32.

Compared with the unfused sequence (cross-pass kernel writing
``messages [T,4,D]``, then the grouped down kernel reading each message
twice), this saves one kernel launch and the messages round-trip at the
cost of recomputing mixture chunks.  The MoE stream's message is not
needed here and is not produced (debug mode returns scores/weights and
inverse-RMS values, computed for all four streams).
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from loop.contract import CONTRACT, NUM_CROSS_PASS_STREAMS

_ALLOWED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)

_HIDDEN_SIZE = CONTRACT.hidden_size
_GATE_RANK = CONTRACT.gate_rank
_NUM_QKV_STREAMS = 3
_BLOCK_CHUNK = 1024  # Nsight: latency-bound; longer chunks shorten the dependent chain
_BLOCK_K = 256  # Nsight: latency-bound (3 CTAs, ~1 us of work in 60 us); wider tiles shorten the dependent-load chain (58.0 vs 61.6 us, bit-identical)
# Measured crossover (direct kernel timing, RTX 5090): num_warps=8 is
# faster for T <= 256 (and spill-free, 88 regs) but slower at T >= 384;
# num_warps=4 (128 regs, 2 minor spills) wins at large T.
_WARPS8_MAX_TOKENS = 256


def _num_warps_for_tokens(num_tokens: int) -> int:
    # Nsight: the T=1 kernel is latency-bound (2% SM duty); 16 warps put
    # more loads in flight (52.8 vs 58.2 us, bit-identical output).
    if num_tokens <= _WARPS8_MAX_TOKENS:
        return 16
    return 4


@triton.jit
def _fused_cross_gate_down_kernel(
    x_ptr,
    b2_ptr,
    b3_ptr,
    query_ptr,
    down_ptr,
    z_ptr,
    scores_ptr,
    weights_ptr,
    inv_x_ptr,
    inv_m_ptr,
    stride_x_token,
    stride_b2_token,
    stride_b3_token,
    stride_query_stream,
    stride_down_stream,
    stride_down_row,
    stride_z_row,
    stride_score_token,
    stride_score_stream,
    HIDDEN_SIZE: tl.constexpr,
    GATE_RANK: tl.constexpr,
    NUM_QKV_STREAMS: tl.constexpr,
    BLOCK_CHUNK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_STREAMS: tl.constexpr,
    BLOCK_RANK: tl.constexpr,
    SCORE_SCALE: tl.constexpr,
    EPSILON: tl.constexpr,
    RETURN_DEBUG: tl.constexpr,
):
    token = tl.program_id(axis=0)
    stream_offsets = tl.arange(0, BLOCK_STREAMS)
    rank_offsets = tl.arange(0, BLOCK_RANK)

    # --- Pass A: source/current statistics + eight raw dots. ---
    ss_x = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)
    ss_b2 = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)
    ss_b3 = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)
    dots_b2 = tl.zeros([BLOCK_STREAMS, BLOCK_CHUNK], dtype=tl.float32)
    dots_b3 = tl.zeros([BLOCK_STREAMS, BLOCK_CHUNK], dtype=tl.float32)

    for chunk_start in range(0, HIDDEN_SIZE, BLOCK_CHUNK):
        chunk_offsets = chunk_start + tl.arange(0, BLOCK_CHUNK)
        chunk_mask = chunk_offsets < HIDDEN_SIZE

        x_values = tl.load(
            x_ptr + token * stride_x_token + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)
        b2_values = tl.load(
            b2_ptr + token * stride_b2_token + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)
        b3_values = tl.load(
            b3_ptr + token * stride_b3_token + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)
        query_values = tl.load(
            query_ptr
            + stream_offsets[:, None] * stride_query_stream
            + chunk_offsets[None, :],
            mask=chunk_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        ss_x += x_values * x_values
        ss_b2 += b2_values * b2_values
        ss_b3 += b3_values * b3_values
        dots_b2 += query_values * b2_values[None, :]
        dots_b3 += query_values * b3_values[None, :]

    inv_x = tl.rsqrt(tl.sum(ss_x, axis=0) / HIDDEN_SIZE + EPSILON)
    inv_b2 = tl.rsqrt(tl.sum(ss_b2, axis=0) / HIDDEN_SIZE + EPSILON)
    inv_b3 = tl.rsqrt(tl.sum(ss_b3, axis=0) / HIDDEN_SIZE + EPSILON)

    scores_b2 = tl.sum(dots_b2, axis=1) * inv_b2 * SCORE_SCALE
    scores_b3 = tl.sum(dots_b3, axis=1) * inv_b3 * SCORE_SCALE

    max_score = tl.maximum(scores_b2, scores_b3)
    exp_b2 = tl.exp(scores_b2 - max_score)
    exp_b3 = tl.exp(scores_b3 - max_score)
    denom = exp_b2 + exp_b3
    weights_b2 = exp_b2 / denom
    weights_b3 = exp_b3 / denom

    if RETURN_DEBUG:
        tl.store(
            scores_ptr
            + token * stride_score_token
            + stream_offsets * stride_score_stream,
            scores_b2,
        )
        tl.store(
            scores_ptr
            + token * stride_score_token
            + stream_offsets * stride_score_stream
            + 1,
            scores_b3,
        )
        tl.store(
            weights_ptr
            + token * stride_score_token
            + stream_offsets * stride_score_stream,
            weights_b2,
        )
        tl.store(
            weights_ptr
            + token * stride_score_token
            + stream_offsets * stride_score_stream
            + 1,
            weights_b3,
        )
        tl.store(inv_x_ptr + token, inv_x)

    # --- Pass B: per-stream message sum-of-squares (mixture streamed). ---
    ss_m = tl.zeros([BLOCK_STREAMS, BLOCK_CHUNK], dtype=tl.float32)
    for chunk_start in range(0, HIDDEN_SIZE, BLOCK_CHUNK):
        chunk_offsets = chunk_start + tl.arange(0, BLOCK_CHUNK)
        chunk_mask = chunk_offsets < HIDDEN_SIZE

        b2_values = tl.load(
            b2_ptr + token * stride_b2_token + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)
        b3_values = tl.load(
            b3_ptr + token * stride_b3_token + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)

        message_tile = (
            (weights_b2 * inv_b2)[:, None] * b2_values[None, :]
            + (weights_b3 * inv_b3)[:, None] * b3_values[None, :]
        )
        ss_m += message_tile * message_tile

    inv_m = tl.rsqrt(
        tl.sum(ss_m, axis=1) / HIDDEN_SIZE + EPSILON
    )  # [BLOCK_STREAMS]

    if RETURN_DEBUG:
        tl.store(
            inv_m_ptr + token * NUM_QKV_STREAMS + stream_offsets,
            inv_m,
            mask=stream_offsets < NUM_QKV_STREAMS,
        )

    # --- Pass C: z per Q/K/V stream, P applied in column blocks. ---
    for stream in tl.static_range(NUM_QKV_STREAMS):
        is_stream = stream_offsets == stream
        w2_s = tl.sum(tl.where(is_stream, weights_b2, 0.0), axis=0)
        w3_s = tl.sum(tl.where(is_stream, weights_b3, 0.0), axis=0)
        inv_m_s = tl.sum(tl.where(is_stream, inv_m, 0.0), axis=0)

        z_acc = tl.zeros([BLOCK_RANK], dtype=tl.float32)

        for k_start in range(0, HIDDEN_SIZE, BLOCK_K):
            k_offsets = k_start + tl.arange(0, BLOCK_K)
            k_mask = k_offsets < HIDDEN_SIZE

            x_values = tl.load(
                x_ptr + token * stride_x_token + k_offsets,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            p_tile_x = tl.load(
                down_ptr
                + stream * stride_down_stream
                + rank_offsets[:, None] * stride_down_row
                + k_offsets[None, :],
                mask=k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            z_acc += tl.sum(
                p_tile_x * (x_values * inv_x)[None, :], axis=1
            )

            b2_values = tl.load(
                b2_ptr + token * stride_b2_token + k_offsets,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            b3_values = tl.load(
                b3_ptr + token * stride_b3_token + k_offsets,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            message_values = (
                w2_s * inv_b2 * b2_values + w3_s * inv_b3 * b3_values
            ) * inv_m_s
            p_tile_m = tl.load(
                down_ptr
                + stream * stride_down_stream
                + rank_offsets[:, None] * stride_down_row
                + (k_offsets + HIDDEN_SIZE)[None, :],
                mask=k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            z_acc += tl.sum(
                p_tile_m * message_values[None, :], axis=1
            )

        tl.store(
            z_ptr
            + (token * NUM_QKV_STREAMS + stream) * stride_z_row
            + rank_offsets,
            z_acc,
            mask=rank_offsets < GATE_RANK,
        )


def fused_cross_gate_down(
    current_mix: torch.Tensor,
    previous_b2: torch.Tensor,
    previous_b3: torch.Tensor,
    queries: torch.Tensor,
    down_weights: torch.Tensor,
    epsilon: float = 1e-6,
    *,
    return_debug: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Fused cross-pass read + Q/K/V gate down projection.

    ``z: [T, 3, 64]`` FP32 for Q/K/V streams.  Debug returns
    ``(z, scores, weights, inv_rms_x, inv_rms_m_qkv)`` with shapes
    ``[T,4,2]``, ``[T,4,2]``, ``[T]``, ``[T,3]``.
    """
    _validate_inputs(
        current_mix, previous_b2, previous_b3, queries, down_weights,
        epsilon,
    )
    num_tokens = current_mix.shape[0]

    z = torch.empty(
        (num_tokens, _NUM_QKV_STREAMS, _GATE_RANK),
        device=current_mix.device,
        dtype=torch.float32,
    )
    if return_debug:
        scores = torch.empty(
            (num_tokens, NUM_CROSS_PASS_STREAMS, 2),
            device=current_mix.device,
            dtype=torch.float32,
        )
        weights = torch.empty_like(scores)
        inv_x = torch.empty(
            num_tokens, device=current_mix.device, dtype=torch.float32
        )
        inv_m = torch.empty(
            (num_tokens, _NUM_QKV_STREAMS),
            device=current_mix.device,
            dtype=torch.float32,
        )
    else:
        scores = weights = inv_x = inv_m = z

    _fused_cross_gate_down_kernel[(num_tokens,)](
        current_mix,
        previous_b2,
        previous_b3,
        queries,
        down_weights,
        z,
        scores,
        weights,
        inv_x,
        inv_m,
        current_mix.stride(0),
        previous_b2.stride(0),
        previous_b3.stride(0),
        queries.stride(0),
        down_weights.stride(0),
        down_weights.stride(1),
        z.stride(1),
        scores.stride(0) if return_debug else 1,
        scores.stride(1) if return_debug else 1,
        HIDDEN_SIZE=_HIDDEN_SIZE,
        GATE_RANK=_GATE_RANK,
        NUM_QKV_STREAMS=_NUM_QKV_STREAMS,
        BLOCK_CHUNK=_BLOCK_CHUNK,
        BLOCK_K=_BLOCK_K,
        BLOCK_STREAMS=triton.next_power_of_2(NUM_CROSS_PASS_STREAMS),
        BLOCK_RANK=triton.next_power_of_2(_GATE_RANK),
        SCORE_SCALE=1.0 / math.sqrt(_HIDDEN_SIZE),
        EPSILON=float(epsilon),
        RETURN_DEBUG=return_debug,
        num_warps=_num_warps_for_tokens(num_tokens),
    )

    if return_debug:
        return z, scores, weights, inv_x, inv_m
    return z


@triton.jit
def _fused_cross_gate_down_split_kernel(
    x_ptr,
    b2_ptr,
    b3_ptr,
    query_ptr,
    down_ptr,
    z_ptr,
    scores_ptr,
    weights_ptr,
    inv_x_ptr,
    inv_m_ptr,
    stride_x_token,
    stride_b2_token,
    stride_b3_token,
    stride_query_stream,
    stride_down_stream,
    stride_down_row,
    stride_z_row,
    stride_score_token,
    stride_score_stream,
    HIDDEN_SIZE: tl.constexpr,
    GATE_RANK: tl.constexpr,
    NUM_QKV_STREAMS: tl.constexpr,
    NUM_RANK_BLOCKS: tl.constexpr,
    BLOCK_CHUNK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_STREAMS: tl.constexpr,
    BLOCK_RANK: tl.constexpr,
    BLOCK_RANK_SLICE: tl.constexpr,
    SCORE_SCALE: tl.constexpr,
    EPSILON: tl.constexpr,
    RETURN_DEBUG: tl.constexpr,
):
    # Grid: (num_tokens, NUM_QKV_STREAMS * NUM_RANK_BLOCKS).  Passes A/B
    # are recomputed per program (cheap, L2-resident); Pass C -- the
    # P-weight streaming that dominates latency in the unsplit kernel
    # -- is parallelised over streams and rank slices.
    token = tl.program_id(axis=0)
    pid_sr = tl.program_id(axis=1)
    stream = pid_sr // NUM_RANK_BLOCKS
    rank_block = pid_sr % NUM_RANK_BLOCKS
    stream_offsets = tl.arange(0, BLOCK_STREAMS)
    rank_offsets = (
        rank_block * BLOCK_RANK_SLICE + tl.arange(0, BLOCK_RANK_SLICE)
    )

    # --- Pass A: identical to the unsplit kernel. ---
    ss_x = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)
    ss_b2 = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)
    ss_b3 = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)
    dots_b2 = tl.zeros([BLOCK_STREAMS, BLOCK_CHUNK], dtype=tl.float32)
    dots_b3 = tl.zeros([BLOCK_STREAMS, BLOCK_CHUNK], dtype=tl.float32)

    for chunk_start in range(0, HIDDEN_SIZE, BLOCK_CHUNK):
        chunk_offsets = chunk_start + tl.arange(0, BLOCK_CHUNK)
        chunk_mask = chunk_offsets < HIDDEN_SIZE

        x_values = tl.load(
            x_ptr + token * stride_x_token + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)
        b2_values = tl.load(
            b2_ptr + token * stride_b2_token + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)
        b3_values = tl.load(
            b3_ptr + token * stride_b3_token + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)
        query_values = tl.load(
            query_ptr
            + stream_offsets[:, None] * stride_query_stream
            + chunk_offsets[None, :],
            mask=chunk_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        ss_x += x_values * x_values
        ss_b2 += b2_values * b2_values
        ss_b3 += b3_values * b3_values
        dots_b2 += query_values * b2_values[None, :]
        dots_b3 += query_values * b3_values[None, :]

    inv_x = tl.rsqrt(tl.sum(ss_x, axis=0) / HIDDEN_SIZE + EPSILON)
    inv_b2 = tl.rsqrt(tl.sum(ss_b2, axis=0) / HIDDEN_SIZE + EPSILON)
    inv_b3 = tl.rsqrt(tl.sum(ss_b3, axis=0) / HIDDEN_SIZE + EPSILON)

    scores_b2 = tl.sum(dots_b2, axis=1) * inv_b2 * SCORE_SCALE
    scores_b3 = tl.sum(dots_b3, axis=1) * inv_b3 * SCORE_SCALE

    max_score = tl.maximum(scores_b2, scores_b3)
    exp_b2 = tl.exp(scores_b2 - max_score)
    exp_b3 = tl.exp(scores_b3 - max_score)
    denom = exp_b2 + exp_b3
    weights_b2 = exp_b2 / denom
    weights_b3 = exp_b3 / denom

    if RETURN_DEBUG:
        # Every program stores identical debug values (benign races,
        # same bits); keeps debug semantics of the unsplit kernel.
        tl.store(
            scores_ptr
            + token * stride_score_token
            + stream_offsets * stride_score_stream,
            scores_b2,
        )
        tl.store(
            scores_ptr
            + token * stride_score_token
            + stream_offsets * stride_score_stream
            + 1,
            scores_b3,
        )
        tl.store(
            weights_ptr
            + token * stride_score_token
            + stream_offsets * stride_score_stream,
            weights_b2,
        )
        tl.store(
            weights_ptr
            + token * stride_score_token
            + stream_offsets * stride_score_stream
            + 1,
            weights_b3,
        )
        tl.store(inv_x_ptr + token, inv_x)

    # Own-stream scalars extracted from the [BLOCK_STREAMS] vectors.
    is_stream = stream_offsets == stream
    w2_s = tl.sum(tl.where(is_stream, weights_b2, 0.0), axis=0)
    w3_s = tl.sum(tl.where(is_stream, weights_b3, 0.0), axis=0)

    # --- Pass B (own stream only): message sum-of-squares. ---
    ss_m_s = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)
    for chunk_start in range(0, HIDDEN_SIZE, BLOCK_CHUNK):
        chunk_offsets = chunk_start + tl.arange(0, BLOCK_CHUNK)
        chunk_mask = chunk_offsets < HIDDEN_SIZE

        b2_values = tl.load(
            b2_ptr + token * stride_b2_token + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)
        b3_values = tl.load(
            b3_ptr + token * stride_b3_token + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)

        message_values = (
            w2_s * inv_b2 * b2_values + w3_s * inv_b3 * b3_values
        )
        ss_m_s += message_values * message_values

    inv_m_s = tl.rsqrt(
        tl.sum(ss_m_s, axis=0) / HIDDEN_SIZE + EPSILON
    )

    if RETURN_DEBUG:
        tl.store(
            inv_m_ptr + token * NUM_QKV_STREAMS + stream,
            inv_m_s,
        )

    # --- Pass C (own stream x rank slice): P applied in column blocks. ---
    z_acc = tl.zeros([BLOCK_RANK_SLICE], dtype=tl.float32)
    for k_start in range(0, HIDDEN_SIZE, BLOCK_K):
        k_offsets = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offsets < HIDDEN_SIZE

        x_values = tl.load(
            x_ptr + token * stride_x_token + k_offsets,
            mask=k_mask,
            other=0.0,
        ).to(tl.float32)
        p_tile_x = tl.load(
            down_ptr
            + stream * stride_down_stream
            + rank_offsets[:, None] * stride_down_row
            + k_offsets[None, :],
            mask=k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        z_acc += tl.sum(
            p_tile_x * (x_values * inv_x)[None, :], axis=1
        )

        b2_values = tl.load(
            b2_ptr + token * stride_b2_token + k_offsets,
            mask=k_mask,
            other=0.0,
        ).to(tl.float32)
        b3_values = tl.load(
            b3_ptr + token * stride_b3_token + k_offsets,
            mask=k_mask,
            other=0.0,
        ).to(tl.float32)
        message_values = (
            w2_s * inv_b2 * b2_values + w3_s * inv_b3 * b3_values
        ) * inv_m_s
        p_tile_m = tl.load(
            down_ptr
            + stream * stride_down_stream
            + rank_offsets[:, None] * stride_down_row
            + (k_offsets + HIDDEN_SIZE)[None, :],
            mask=k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        z_acc += tl.sum(
            p_tile_m * message_values[None, :], axis=1
        )

    tl.store(
        z_ptr
        + (token * NUM_QKV_STREAMS + stream) * stride_z_row
        + rank_offsets,
        z_acc,
        mask=rank_offsets < GATE_RANK,
    )


@triton.jit
def _tanh_fp32(values):
    clamped = tl.minimum(tl.maximum(values, -20.0), 20.0)
    exp_neg2x = tl.exp(-2.0 * clamped)
    return (1.0 - exp_neg2x) / (1.0 + exp_neg2x)


@triton.jit
def _fused_cross_gate_mixed_kernel(
    x_ptr,
    b2_ptr,
    b3_ptr,
    query_ptr,
    down_ptr,
    forget_ptr,
    gain_ptr,
    mixed_ptr,
    stride_x_token,
    stride_b2_token,
    stride_b3_token,
    stride_query_stream,
    stride_down_stream,
    stride_down_row,
    stride_fg_stream,
    stride_fg_row,
    stride_mixed_row,
    HIDDEN_SIZE: tl.constexpr,
    GATE_RANK: tl.constexpr,
    NUM_QKV_STREAMS: tl.constexpr,
    BLOCK_CHUNK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_STREAMS: tl.constexpr,
    BLOCK_RANK: tl.constexpr,
    BLOCK_DCHUNK: tl.constexpr,
    SCORE_SCALE: tl.constexpr,
    EPSILON: tl.constexpr,
):
    # Grid (num_tokens, NUM_QKV_STREAMS): Passes A/B as in the split
    # kernel (own stream), Pass C full-rank z, Pass D forget/gain apply
    # with the mixture recomputed in chunks (no messages round-trip).
    token = tl.program_id(axis=0)
    stream = tl.program_id(axis=1)
    stream_offsets = tl.arange(0, BLOCK_STREAMS)
    rank_offsets = tl.arange(0, BLOCK_RANK)

    ss_x = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)
    ss_b2 = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)
    ss_b3 = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)
    dots_b2 = tl.zeros([BLOCK_STREAMS, BLOCK_CHUNK], dtype=tl.float32)
    dots_b3 = tl.zeros([BLOCK_STREAMS, BLOCK_CHUNK], dtype=tl.float32)

    for chunk_start in range(0, HIDDEN_SIZE, BLOCK_CHUNK):
        chunk_offsets = chunk_start + tl.arange(0, BLOCK_CHUNK)
        chunk_mask = chunk_offsets < HIDDEN_SIZE

        x_values = tl.load(
            x_ptr + token * stride_x_token + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)
        b2_values = tl.load(
            b2_ptr + token * stride_b2_token + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)
        b3_values = tl.load(
            b3_ptr + token * stride_b3_token + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)
        query_values = tl.load(
            query_ptr
            + stream_offsets[:, None] * stride_query_stream
            + chunk_offsets[None, :],
            mask=chunk_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        ss_x += x_values * x_values
        ss_b2 += b2_values * b2_values
        ss_b3 += b3_values * b3_values
        dots_b2 += query_values * b2_values[None, :]
        dots_b3 += query_values * b3_values[None, :]

    inv_x = tl.rsqrt(tl.sum(ss_x, axis=0) / HIDDEN_SIZE + EPSILON)
    inv_b2 = tl.rsqrt(tl.sum(ss_b2, axis=0) / HIDDEN_SIZE + EPSILON)
    inv_b3 = tl.rsqrt(tl.sum(ss_b3, axis=0) / HIDDEN_SIZE + EPSILON)

    scores_b2 = tl.sum(dots_b2, axis=1) * inv_b2 * SCORE_SCALE
    scores_b3 = tl.sum(dots_b3, axis=1) * inv_b3 * SCORE_SCALE

    max_score = tl.maximum(scores_b2, scores_b3)
    exp_b2 = tl.exp(scores_b2 - max_score)
    exp_b3 = tl.exp(scores_b3 - max_score)
    denom = exp_b2 + exp_b3
    weights_b2 = exp_b2 / denom
    weights_b3 = exp_b3 / denom

    is_stream = stream_offsets == stream
    w2_s = tl.sum(tl.where(is_stream, weights_b2, 0.0), axis=0)
    w3_s = tl.sum(tl.where(is_stream, weights_b3, 0.0), axis=0)

    ss_m_s = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)
    for chunk_start in range(0, HIDDEN_SIZE, BLOCK_CHUNK):
        chunk_offsets = chunk_start + tl.arange(0, BLOCK_CHUNK)
        chunk_mask = chunk_offsets < HIDDEN_SIZE

        b2_values = tl.load(
            b2_ptr + token * stride_b2_token + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)
        b3_values = tl.load(
            b3_ptr + token * stride_b3_token + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)

        message_values = (
            w2_s * inv_b2 * b2_values + w3_s * inv_b3 * b3_values
        )
        ss_m_s += message_values * message_values

    inv_m_s = tl.rsqrt(tl.sum(ss_m_s, axis=0) / HIDDEN_SIZE + EPSILON)

    # Pass C: full-rank z for this stream.
    z_acc = tl.zeros([BLOCK_RANK], dtype=tl.float32)
    for k_start in range(0, HIDDEN_SIZE, BLOCK_K):
        k_offsets = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offsets < HIDDEN_SIZE

        x_values = tl.load(
            x_ptr + token * stride_x_token + k_offsets,
            mask=k_mask,
            other=0.0,
        ).to(tl.float32)
        p_tile_x = tl.load(
            down_ptr
            + stream * stride_down_stream
            + rank_offsets[:, None] * stride_down_row
            + k_offsets[None, :],
            mask=k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        z_acc += tl.sum(p_tile_x * (x_values * inv_x)[None, :], axis=1)

        b2_values = tl.load(
            b2_ptr + token * stride_b2_token + k_offsets,
            mask=k_mask,
            other=0.0,
        ).to(tl.float32)
        b3_values = tl.load(
            b3_ptr + token * stride_b3_token + k_offsets,
            mask=k_mask,
            other=0.0,
        ).to(tl.float32)
        message_values = (
            w2_s * inv_b2 * b2_values + w3_s * inv_b3 * b3_values
        ) * inv_m_s
        p_tile_m = tl.load(
            down_ptr
            + stream * stride_down_stream
            + rank_offsets[:, None] * stride_down_row
            + (k_offsets + HIDDEN_SIZE)[None, :],
            mask=k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        z_acc += tl.sum(p_tile_m * message_values[None, :], axis=1)

    # Pass D: forget/gain apply + mix, mixture recomputed per chunk.
    mixed_base = mixed_ptr + (token * NUM_QKV_STREAMS + stream) * stride_mixed_row
    for d_start in range(0, HIDDEN_SIZE, BLOCK_DCHUNK):
        d_offsets = d_start + tl.arange(0, BLOCK_DCHUNK)
        d_mask = d_offsets < HIDDEN_SIZE

        f_tile = tl.load(
            forget_ptr
            + stream * stride_fg_stream
            + d_offsets[:, None] * stride_fg_row
            + rank_offsets[None, :],
            mask=d_mask[:, None] & (rank_offsets < GATE_RANK)[None, :],
            other=0.0,
        ).to(tl.float32)
        g_tile = tl.load(
            gain_ptr
            + stream * stride_fg_stream
            + d_offsets[:, None] * stride_fg_row
            + rank_offsets[None, :],
            mask=d_mask[:, None] & (rank_offsets < GATE_RANK)[None, :],
            other=0.0,
        ).to(tl.float32)
        kappa = 1.0 - _tanh_fp32(tl.sum(f_tile * z_acc[None, :], axis=1))
        gamma = _tanh_fp32(tl.sum(g_tile * z_acc[None, :], axis=1))

        x_values = tl.load(
            x_ptr + token * stride_x_token + d_offsets,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)
        b2_values = tl.load(
            b2_ptr + token * stride_b2_token + d_offsets,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)
        b3_values = tl.load(
            b3_ptr + token * stride_b3_token + d_offsets,
            mask=d_mask,
            other=0.0,
        ).to(tl.float32)
        m_values = w2_s * inv_b2 * b2_values + w3_s * inv_b3 * b3_values

        tl.store(
            mixed_base + d_offsets,
            kappa * x_values + gamma * m_values,
            mask=d_mask,
        )


def fused_cross_gate_mixed(
    current_mix: torch.Tensor,
    previous_b2: torch.Tensor,
    previous_b3: torch.Tensor,
    queries: torch.Tensor,
    down_weights: torch.Tensor,
    forget_weights: torch.Tensor,
    gain_weights: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Fused cross-pass read + full Q/K/V gate (down + forget/gain + mix).

    ``mixed: [T, 3, 2304]`` in ``current_mix`` dtype -- the same output
    as ``grouped_three_gate_qkv(current_mix, cross_pass_read(b2, b3,
    queries)[:, :3], down, forget, gain)`` but in one launch (messages
    are recomputed in-register, never materialised).  ``forget`` /
    ``gain`` weights: ``[3, 2304, 64]`` stacked in Q/K/V order.
    """
    _validate_inputs(
        current_mix, previous_b2, previous_b3, queries, down_weights,
        epsilon,
    )
    for name, weights in (
        ("forget_weights", forget_weights),
        ("gain_weights", gain_weights),
    ):
        if tuple(weights.shape) != (
            _NUM_QKV_STREAMS,
            _HIDDEN_SIZE,
            _GATE_RANK,
        ):
            raise ValueError(
                f"{name} must have shape [{_NUM_QKV_STREAMS}, "
                f"{_HIDDEN_SIZE}, {_GATE_RANK}], received "
                f"{tuple(weights.shape)}"
            )
        if weights.dtype != current_mix.dtype:
            raise TypeError(f"{name} must match current_mix dtype")
        if weights.device != current_mix.device:
            raise ValueError(f"{name} must be on current_mix device")
    # Kernel shares F/G stride parameters; require packed layouts.
    forget_weights = forget_weights.contiguous()
    gain_weights = gain_weights.contiguous()

    num_tokens = current_mix.shape[0]
    mixed = torch.empty(
        (num_tokens, _NUM_QKV_STREAMS, _HIDDEN_SIZE),
        device=current_mix.device,
        dtype=current_mix.dtype,
    )
    _fused_cross_gate_mixed_kernel[(num_tokens, _NUM_QKV_STREAMS)](
        current_mix,
        previous_b2,
        previous_b3,
        queries,
        down_weights,
        forget_weights,
        gain_weights,
        mixed,
        current_mix.stride(0),
        previous_b2.stride(0),
        previous_b3.stride(0),
        queries.stride(0),
        down_weights.stride(0),
        down_weights.stride(1),
        forget_weights.stride(0),
        forget_weights.stride(1),
        mixed.stride(1),
        HIDDEN_SIZE=_HIDDEN_SIZE,
        GATE_RANK=_GATE_RANK,
        NUM_QKV_STREAMS=_NUM_QKV_STREAMS,
        BLOCK_CHUNK=_BLOCK_CHUNK,
        BLOCK_K=_BLOCK_K,
        BLOCK_STREAMS=triton.next_power_of_2(NUM_CROSS_PASS_STREAMS),
        BLOCK_RANK=triton.next_power_of_2(_GATE_RANK),
        BLOCK_DCHUNK=256,
        SCORE_SCALE=1.0 / math.sqrt(_HIDDEN_SIZE),
        EPSILON=float(epsilon),
        num_warps=_num_warps_for_tokens(num_tokens),
    )
    return mixed


def fused_cross_gate_down_split(
    current_mix: torch.Tensor,
    previous_b2: torch.Tensor,
    previous_b3: torch.Tensor,
    queries: torch.Tensor,
    down_weights: torch.Tensor,
    epsilon: float = 1e-6,
    *,
    return_debug: bool = False,
    rank_blocks: int = 2,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Stream/rank-split variant of :func:`fused_cross_gate_down`.

    Same math and outputs (``z: [T, 3, 64]`` FP32; debug tuple as in
    the unsplit wrapper).  Grid ``(T, 3 * rank_blocks)`` parallelises
    the P-streaming Pass C, which is pure latency in the unsplit
    kernel at small T (66 us at both T=1 and T=128 measured).
    """
    _validate_inputs(
        current_mix, previous_b2, previous_b3, queries, down_weights,
        epsilon,
    )
    block_rank = triton.next_power_of_2(_GATE_RANK)
    if rank_blocks <= 0 or block_rank % rank_blocks != 0:
        raise ValueError(
            f"rank_blocks={rank_blocks} must divide BLOCK_RANK={block_rank}"
        )
    num_tokens = current_mix.shape[0]

    z = torch.empty(
        (num_tokens, _NUM_QKV_STREAMS, _GATE_RANK),
        device=current_mix.device,
        dtype=torch.float32,
    )
    if return_debug:
        scores = torch.empty(
            (num_tokens, NUM_CROSS_PASS_STREAMS, 2),
            device=current_mix.device,
            dtype=torch.float32,
        )
        weights = torch.empty_like(scores)
        inv_x = torch.empty(
            num_tokens, device=current_mix.device, dtype=torch.float32
        )
        inv_m = torch.empty(
            (num_tokens, _NUM_QKV_STREAMS),
            device=current_mix.device,
            dtype=torch.float32,
        )
    else:
        scores = weights = inv_x = inv_m = z

    _fused_cross_gate_down_split_kernel[
        (num_tokens, _NUM_QKV_STREAMS * rank_blocks)
    ](
        current_mix,
        previous_b2,
        previous_b3,
        queries,
        down_weights,
        z,
        scores,
        weights,
        inv_x,
        inv_m,
        current_mix.stride(0),
        previous_b2.stride(0),
        previous_b3.stride(0),
        queries.stride(0),
        down_weights.stride(0),
        down_weights.stride(1),
        z.stride(1),
        scores.stride(0) if return_debug else 1,
        scores.stride(1) if return_debug else 1,
        HIDDEN_SIZE=_HIDDEN_SIZE,
        GATE_RANK=_GATE_RANK,
        NUM_QKV_STREAMS=_NUM_QKV_STREAMS,
        NUM_RANK_BLOCKS=rank_blocks,
        BLOCK_CHUNK=_BLOCK_CHUNK,
        BLOCK_K=_BLOCK_K,
        BLOCK_STREAMS=triton.next_power_of_2(NUM_CROSS_PASS_STREAMS),
        BLOCK_RANK=block_rank,
        BLOCK_RANK_SLICE=block_rank // rank_blocks,
        SCORE_SCALE=1.0 / math.sqrt(_HIDDEN_SIZE),
        EPSILON=float(epsilon),
        RETURN_DEBUG=return_debug,
        num_warps=_num_warps_for_tokens(num_tokens),
    )

    if return_debug:
        return z, scores, weights, inv_x, inv_m
    return z


def _validate_inputs(x, b2, b3, queries, down_weights, epsilon):
    tensors = (
        ("current_mix", x),
        ("previous_b2", b2),
        ("previous_b3", b3),
        ("queries", queries),
        ("down_weights", down_weights),
    )
    for name, tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor")
        if tensor.dtype not in _ALLOWED_DTYPES:
            raise TypeError(
                f"{name} must use FP16, BF16 or FP32, "
                f"received {tensor.dtype}"
            )
        if tensor.stride(-1) != 1:
            raise ValueError(
                f"{name} must be contiguous along its last dimension"
            )

    for name, tensor in (("current_mix", x), ("previous_b2", b2), ("previous_b3", b3)):
        if tensor.ndim != 2 or tensor.shape[1] != _HIDDEN_SIZE or tensor.shape[0] <= 0:
            raise ValueError(f"{name} must have shape [T, {_HIDDEN_SIZE}]")
    if b2.shape != x.shape or b3.shape != x.shape:
        raise ValueError("previous_b2/previous_b3 must match current_mix shape")
    if tuple(queries.shape) != (NUM_CROSS_PASS_STREAMS, _HIDDEN_SIZE):
        raise ValueError(
            f"queries must have shape [{NUM_CROSS_PASS_STREAMS}, "
            f"{_HIDDEN_SIZE}]"
        )
    if tuple(down_weights.shape) != (
        _NUM_QKV_STREAMS,
        _GATE_RANK,
        CONTRACT.gate_down_width,
    ):
        raise ValueError(
            f"down_weights must have shape [{_NUM_QKV_STREAMS}, "
            f"{_GATE_RANK}, {CONTRACT.gate_down_width}]"
        )
    for name, tensor in tensors[1:]:
        if tensor.dtype != x.dtype:
            raise TypeError(f"{name} must use the same dtype as current_mix")
        if tensor.device != x.device:
            raise ValueError(
                f"{name} and current_mix must be on the same device"
            )

    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise TypeError("epsilon must be a real scalar")
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and greater than zero")


__all__ = [
    "fused_cross_gate_down",
    "fused_cross_gate_down_split",
    "fused_cross_gate_mixed",
]
