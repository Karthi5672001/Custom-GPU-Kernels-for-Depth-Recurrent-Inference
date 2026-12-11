"""Triton kernel for the fused four-way cross-pass reader.

One program handles one token and all four streams (Q, K, V, MoE).  It:

1. streams each previous-pass source (B2, B3) in hidden-dimension chunks,
   accumulating its FP32 sum of squares and the four raw query dot
   products, giving ``inv_rms`` and four scores per source (8 total);
2. applies four numerically stable two-value softmaxes;
3. streams both sources again to accumulate the four messages.

Normalised B2/B3 are never materialised in global memory.  Scores and
weights live in ``[4]`` register vectors; messages accumulate in a
``[4, BLOCK_CHUNK]`` register tile.  Debug mode may also return FP32
``scores``/``weights`` of shape ``[T, 4, 2]``; production mode returns
only ``messages``.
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

_BLOCK_CHUNK = 1024
_NUM_WARPS = 8


@triton.jit
def _source_stats_and_scores(
    source_ptr,
    query_ptr,
    token,
    stride_source_token,
    stride_query_stream,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_CHUNK: tl.constexpr,
    BLOCK_STREAMS: tl.constexpr,
    SCORE_SCALE: tl.constexpr,
    EPSILON: tl.constexpr,
):
    stream_offsets = tl.arange(0, BLOCK_STREAMS)

    sum_squares_vec = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)
    dots_tile = tl.zeros(
        [BLOCK_STREAMS, BLOCK_CHUNK], dtype=tl.float32
    )

    for chunk_start in range(0, HIDDEN_SIZE, BLOCK_CHUNK):
        chunk_offsets = chunk_start + tl.arange(0, BLOCK_CHUNK)
        chunk_mask = chunk_offsets < HIDDEN_SIZE

        values = tl.load(
            source_ptr + token * stride_source_token + chunk_offsets,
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

        sum_squares_vec += values * values
        dots_tile += query_values * values[None, :]

    inv_rms = tl.rsqrt(
        tl.sum(sum_squares_vec, axis=0) / HIDDEN_SIZE + EPSILON
    )
    scores = tl.sum(dots_tile, axis=1) * inv_rms * SCORE_SCALE
    return inv_rms, scores


@triton.jit
def _cross_pass_read_kernel(
    b2_ptr,
    b3_ptr,
    query_ptr,
    messages_ptr,
    scores_ptr,
    weights_ptr,
    stride_b2_token,
    stride_b3_token,
    stride_query_stream,
    stride_message_token,
    stride_message_stream,
    stride_score_token,
    stride_score_stream,
    HIDDEN_SIZE: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    BLOCK_STREAMS: tl.constexpr,
    BLOCK_CHUNK: tl.constexpr,
    SCORE_SCALE: tl.constexpr,
    EPSILON: tl.constexpr,
    RETURN_DEBUG: tl.constexpr,
):
    token = tl.program_id(axis=0)
    stream_offsets = tl.arange(0, BLOCK_STREAMS)
    stream_mask = stream_offsets < NUM_STREAMS

    inv_b2, scores_b2 = _source_stats_and_scores(
        b2_ptr,
        query_ptr,
        token,
        stride_b2_token,
        stride_query_stream,
        HIDDEN_SIZE,
        BLOCK_CHUNK,
        BLOCK_STREAMS,
        SCORE_SCALE,
        EPSILON,
    )
    inv_b3, scores_b3 = _source_stats_and_scores(
        b3_ptr,
        query_ptr,
        token,
        stride_b3_token,
        stride_query_stream,
        HIDDEN_SIZE,
        BLOCK_CHUNK,
        BLOCK_STREAMS,
        SCORE_SCALE,
        EPSILON,
    )

    # Four stable two-value softmaxes, one per stream.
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
            mask=stream_mask,
        )
        tl.store(
            scores_ptr
            + token * stride_score_token
            + stream_offsets * stride_score_stream
            + 1,
            scores_b3,
            mask=stream_mask,
        )
        tl.store(
            weights_ptr
            + token * stride_score_token
            + stream_offsets * stride_score_stream,
            weights_b2,
            mask=stream_mask,
        )
        tl.store(
            weights_ptr
            + token * stride_score_token
            + stream_offsets * stride_score_stream
            + 1,
            weights_b3,
            mask=stream_mask,
        )

    # Weighted mix: stream each source once more, chunk by chunk.  The
    # [NUM_STREAMS, BLOCK_CHUNK] accumulator holds all four messages for
    # the current chunk; normalised sources are never materialised.
    for chunk_start in range(0, HIDDEN_SIZE, BLOCK_CHUNK):
        chunk_offsets = chunk_start + tl.arange(0, BLOCK_CHUNK)
        chunk_mask = chunk_offsets < HIDDEN_SIZE

        values_b2 = tl.load(
            b2_ptr + token * stride_b2_token + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)
        values_b3 = tl.load(
            b3_ptr + token * stride_b3_token + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)

        mixed_tile = (
            (weights_b2 * inv_b2)[:, None] * values_b2[None, :]
            + (weights_b3 * inv_b3)[:, None] * values_b3[None, :]
        )

        tl.store(
            messages_ptr
            + token * stride_message_token
            + stream_offsets[:, None] * stride_message_stream
            + chunk_offsets[None, :],
            mixed_tile,
            mask=chunk_mask[None, :] & stream_mask[:, None],
        )


def cross_pass_read(
    previous_b2: torch.Tensor,
    previous_b3: torch.Tensor,
    queries: torch.Tensor,
    epsilon: float = 1e-6,
    *,
    return_debug: bool = False,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Run the fused Triton four-way cross-pass reader.

    Parameters
    ----------
    previous_b2, previous_b3:
        ``[T, 2304]`` frozen previous-pass block sums (FP16/BF16/FP32
        CUDA, contiguous along hidden).
    queries:
        ``[4, 2304]`` in Q, K, V, MoE order
        (:class:`loop.contract.CrossPassStream`), same dtype/device.
    epsilon:
        Positive RMSNorm epsilon.
    return_debug:
        Also return FP32 ``scores`` and ``weights`` ``[T, 4, 2]``.

    Returns
    -------
    messages ``[T, 4, 2304]`` in the input dtype, or
    ``(messages, scores, weights)`` when ``return_debug=True``.
    """
    _validate_inputs(previous_b2, previous_b3, queries, epsilon)

    num_tokens, hidden_size = previous_b2.shape

    messages = torch.empty(
        (num_tokens, NUM_CROSS_PASS_STREAMS, hidden_size),
        device=previous_b2.device,
        dtype=previous_b2.dtype,
    )

    if return_debug:
        scores = torch.empty(
            (num_tokens, NUM_CROSS_PASS_STREAMS, 2),
            device=previous_b2.device,
            dtype=torch.float32,
        )
        weights = torch.empty_like(scores)
    else:
        scores = messages
        weights = messages

    _cross_pass_read_kernel[(num_tokens,)](
        previous_b2,
        previous_b3,
        queries,
        messages,
        scores,
        weights,
        previous_b2.stride(0),
        previous_b3.stride(0),
        queries.stride(0),
        messages.stride(0),
        messages.stride(1),
        scores.stride(0) if return_debug else 1,
        scores.stride(1) if return_debug else 1,
        HIDDEN_SIZE=hidden_size,
        NUM_STREAMS=NUM_CROSS_PASS_STREAMS,
        BLOCK_STREAMS=triton.next_power_of_2(NUM_CROSS_PASS_STREAMS),
        BLOCK_CHUNK=_BLOCK_CHUNK,
        SCORE_SCALE=1.0 / math.sqrt(hidden_size),
        EPSILON=float(epsilon),
        RETURN_DEBUG=return_debug,
        num_warps=_NUM_WARPS,
    )

    if return_debug:
        return messages, scores, weights
    return messages


def _validate_inputs(
    previous_b2: torch.Tensor,
    previous_b3: torch.Tensor,
    queries: torch.Tensor,
    epsilon: float,
) -> None:
    for name, tensor in (
        ("previous_b2", previous_b2),
        ("previous_b3", previous_b3),
        ("queries", queries),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor")

    for name, tensor in (
        ("previous_b2", previous_b2),
        ("previous_b3", previous_b3),
    ):
        if tensor.ndim != 2:
            raise ValueError(f"{name} must have shape [T, hidden_size]")
        if tensor.shape[0] <= 0:
            raise ValueError(f"{name} must contain at least one token")
        if tensor.shape[1] != CONTRACT.hidden_size:
            raise ValueError(
                f"{name} hidden size must be {CONTRACT.hidden_size}, "
                f"received {tensor.shape[1]}"
            )
        if tensor.dtype not in _ALLOWED_DTYPES:
            raise TypeError(
                f"{name} must use FP16, BF16 or FP32, "
                f"received {tensor.dtype}"
            )
        if tensor.stride(-1) != 1:
            raise ValueError(
                f"{name} must be contiguous along the hidden dimension"
            )

    num_tokens = previous_b2.shape[0]

    if previous_b3.shape[0] != num_tokens:
        raise ValueError(
            "previous_b2 and previous_b3 must have the same token count"
        )
    if previous_b3.dtype != previous_b2.dtype:
        raise TypeError(
            "previous_b2 and previous_b3 must use the same dtype"
        )
    if previous_b3.device != previous_b2.device:
        raise ValueError(
            "previous_b2 and previous_b3 must be on the same device"
        )

    if queries.ndim != 2:
        raise ValueError(
            f"queries must have shape [{NUM_CROSS_PASS_STREAMS}, "
            "hidden_size]"
        )
    if queries.shape[0] != NUM_CROSS_PASS_STREAMS:
        raise ValueError(
            f"queries must contain {NUM_CROSS_PASS_STREAMS} streams "
            f"(Q, K, V, MOE), received {queries.shape[0]}"
        )
    if queries.shape[1] != CONTRACT.hidden_size:
        raise ValueError(
            "queries hidden size must be "
            f"{CONTRACT.hidden_size}, received {queries.shape[1]}"
        )
    if queries.dtype not in _ALLOWED_DTYPES:
        raise TypeError(
            "queries must use FP16, BF16 or FP32, "
            f"received {queries.dtype}"
        )
    if queries.dtype != previous_b2.dtype:
        raise TypeError("queries and previous_b2 must use the same dtype")
    if queries.device != previous_b2.device:
        raise ValueError(
            "queries and previous_b2 must be on the same device"
        )
    if queries.stride(-1) != 1:
        raise ValueError(
            "queries must be contiguous along the hidden dimension"
        )

    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise TypeError("epsilon must be a real scalar")
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and greater than zero")


@triton.jit
def _cross_stats_kernel(
    b2_ptr,
    b3_ptr,
    query_ptr,
    ss_partial_ptr,
    dot_partial_ptr,
    stride_b2_token,
    stride_b3_token,
    stride_query_stream,
    NUM_CHUNKS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_CHUNK: tl.constexpr,
    BLOCK_STREAMS: tl.constexpr,
):
    token = tl.program_id(axis=0)
    chunk_idx = tl.program_id(axis=1)
    stream_offsets = tl.arange(0, BLOCK_STREAMS)

    chunk_offsets = chunk_idx * BLOCK_CHUNK + tl.arange(0, BLOCK_CHUNK)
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
    query_values = tl.load(
        query_ptr
        + stream_offsets[:, None] * stride_query_stream
        + chunk_offsets[None, :],
        mask=chunk_mask[None, :],
        other=0.0,
    ).to(tl.float32)

    ss_base = token * (NUM_CHUNKS * 2) + chunk_idx * 2
    tl.store(ss_partial_ptr + ss_base, tl.sum(b2_values * b2_values, axis=0))
    tl.store(ss_partial_ptr + ss_base + 1, tl.sum(b3_values * b3_values, axis=0))

    dot_base = token * (NUM_CHUNKS * 8) + chunk_idx * 8
    tl.store(
        dot_partial_ptr + dot_base + stream_offsets * 2,
        tl.sum(query_values * b2_values[None, :], axis=1),
    )
    tl.store(
        dot_partial_ptr + dot_base + stream_offsets * 2 + 1,
        tl.sum(query_values * b3_values[None, :], axis=1),
    )


@triton.jit
def _cross_mix_kernel(
    b2_ptr,
    b3_ptr,
    ss_partial_ptr,
    dot_partial_ptr,
    messages_ptr,
    scores_ptr,
    weights_ptr,
    stride_b2_token,
    stride_b3_token,
    stride_message_token,
    stride_message_stream,
    stride_score_token,
    stride_score_stream,
    HIDDEN_SIZE: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    BLOCK_CHUNK: tl.constexpr,
    BLOCK_STREAMS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    SCORE_SCALE: tl.constexpr,
    EPSILON: tl.constexpr,
    RETURN_DEBUG: tl.constexpr,
):
    token = tl.program_id(axis=0)
    chunk_idx = tl.program_id(axis=1)
    stream_offsets = tl.arange(0, BLOCK_STREAMS)
    chunk_offsets = tl.arange(0, BLOCK_C)
    chunk_mask_c = chunk_offsets < NUM_CHUNKS

    ss_tile = tl.load(
        ss_partial_ptr
        + token * (NUM_CHUNKS * 2)
        + chunk_offsets[:, None] * 2
        + tl.arange(0, 2)[None, :],
        mask=chunk_mask_c[:, None],
        other=0.0,
    )
    inverse_rms = tl.rsqrt(
        tl.sum(ss_tile, axis=0) / HIDDEN_SIZE + EPSILON
    )  # [2]

    dot_tile = tl.load(
        dot_partial_ptr
        + token * (NUM_CHUNKS * 8)
        + chunk_offsets[:, None, None] * 8
        + stream_offsets[None, :, None] * 2
        + tl.arange(0, 2)[None, None, :],
        mask=chunk_mask_c[:, None, None],
        other=0.0,
    )  # [BLOCK_C, BLOCK_STREAMS, 2]
    scores = (
        tl.sum(dot_tile, axis=0) * inverse_rms[None, :] * SCORE_SCALE
    )  # [BLOCK_STREAMS, 2]

    max_score = tl.max(scores, axis=1)
    exp_scores = tl.exp(scores - max_score[:, None])
    weights = exp_scores / tl.sum(exp_scores, axis=1)[:, None]

    if RETURN_DEBUG and chunk_idx == 0:
        tl.store(
            scores_ptr
            + token * stride_score_token
            + stream_offsets * stride_score_stream,
            tl.sum(
                tl.where(
                    tl.arange(0, 2)[None, :] == 0, scores, 0.0
                ),
                axis=1,
            ),
        )
        tl.store(
            scores_ptr
            + token * stride_score_token
            + stream_offsets * stride_score_stream
            + 1,
            tl.sum(
                tl.where(
                    tl.arange(0, 2)[None, :] == 1, scores, 0.0
                ),
                axis=1,
            ),
        )
        tl.store(
            weights_ptr
            + token * stride_score_token
            + stream_offsets * stride_score_stream,
            tl.sum(
                tl.where(
                    tl.arange(0, 2)[None, :] == 0, weights, 0.0
                ),
                axis=1,
            ),
        )
        tl.store(
            weights_ptr
            + token * stride_score_token
            + stream_offsets * stride_score_stream
            + 1,
            tl.sum(
                tl.where(
                    tl.arange(0, 2)[None, :] == 1, weights, 0.0
                ),
                axis=1,
            ),
        )

    hidden_offsets = chunk_idx * BLOCK_CHUNK + tl.arange(0, BLOCK_CHUNK)
    hidden_mask = hidden_offsets < HIDDEN_SIZE
    b2_values = tl.load(
        b2_ptr + token * stride_b2_token + hidden_offsets,
        mask=hidden_mask,
        other=0.0,
    ).to(tl.float32)
    b3_values = tl.load(
        b3_ptr + token * stride_b3_token + hidden_offsets,
        mask=hidden_mask,
        other=0.0,
    ).to(tl.float32)

    src_offsets = tl.arange(0, 2)
    w_b2 = tl.sum(
        tl.where(src_offsets[None, :] == 0, weights, 0.0), axis=1
    )
    w_b3 = tl.sum(
        tl.where(src_offsets[None, :] == 1, weights, 0.0), axis=1
    )
    inv_b2 = tl.sum(
        tl.where(src_offsets == 0, inverse_rms, 0.0), axis=0
    )
    inv_b3 = tl.sum(
        tl.where(src_offsets == 1, inverse_rms, 0.0), axis=0
    )

    message_tile = (
        (w_b2 * inv_b2)[:, None] * b2_values[None, :]
        + (w_b3 * inv_b3)[:, None] * b3_values[None, :]
    )
    tl.store(
        messages_ptr
        + token * stride_message_token
        + stream_offsets[:, None] * stride_message_stream
        + hidden_offsets[None, :],
        message_tile,
        mask=hidden_mask[None, :],
    )


def cross_pass_read_chunked(
    previous_b2: torch.Tensor,
    previous_b3: torch.Tensor,
    queries: torch.Tensor,
    epsilon: float = 1e-6,
    *,
    return_debug: bool = False,
    chunk_size: int = 512,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunk-parallel cross-pass read (stats kernel + mix kernel).

    Parallelism is ``T * ceil(D/chunk_size)`` programs per pass instead
    of ``T``.  Numerics match `cross_pass_read` up to reduction order.
    """
    _validate_inputs(previous_b2, previous_b3, queries, epsilon)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    num_tokens, hidden_size = previous_b2.shape
    num_chunks = triton.cdiv(hidden_size, chunk_size)

    messages = torch.empty(
        (num_tokens, NUM_CROSS_PASS_STREAMS, hidden_size),
        device=previous_b2.device,
        dtype=previous_b2.dtype,
    )
    if return_debug:
        scores = torch.empty(
            (num_tokens, NUM_CROSS_PASS_STREAMS, 2),
            device=previous_b2.device,
            dtype=torch.float32,
        )
        weights = torch.empty_like(scores)
    else:
        scores = messages
        weights = messages

    ss_partial = torch.empty(
        (num_tokens, num_chunks * 2),
        device=previous_b2.device,
        dtype=torch.float32,
    )
    dot_partial = torch.empty(
        (num_tokens, num_chunks * 8),
        device=previous_b2.device,
        dtype=torch.float32,
    )

    grid = (num_tokens, num_chunks)
    _cross_stats_kernel[grid](
        previous_b2,
        previous_b3,
        queries,
        ss_partial,
        dot_partial,
        previous_b2.stride(0),
        previous_b3.stride(0),
        queries.stride(0),
        NUM_CHUNKS=num_chunks,
        HIDDEN_SIZE=hidden_size,
        BLOCK_CHUNK=chunk_size,
        BLOCK_STREAMS=triton.next_power_of_2(NUM_CROSS_PASS_STREAMS),
        num_warps=4,
    )
    _cross_mix_kernel[grid](
        previous_b2,
        previous_b3,
        ss_partial,
        dot_partial,
        messages,
        scores,
        weights,
        previous_b2.stride(0),
        previous_b3.stride(0),
        messages.stride(0),
        messages.stride(1),
        scores.stride(0) if return_debug else 1,
        scores.stride(1) if return_debug else 1,
        HIDDEN_SIZE=hidden_size,
        NUM_CHUNKS=num_chunks,
        BLOCK_CHUNK=chunk_size,
        BLOCK_STREAMS=triton.next_power_of_2(NUM_CROSS_PASS_STREAMS),
        BLOCK_C=triton.next_power_of_2(num_chunks),
        SCORE_SCALE=1.0 / math.sqrt(hidden_size),
        EPSILON=float(epsilon),
        RETURN_DEBUG=return_debug,
        num_warps=4,
    )

    if return_debug:
        return messages, scores, weights
    return messages


__all__ = ["cross_pass_read", "cross_pass_read_chunked"]
