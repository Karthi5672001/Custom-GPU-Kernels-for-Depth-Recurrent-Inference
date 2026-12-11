"""Triton kernel for current-depth AttnRes reads.

One program handles one token.  For each visible source the kernel:

1. streams the source in hidden-dimension chunks, accumulating the sum of
   squares and the raw query dot product in FP32;
2. forms ``inv_rms`` and the scaled score
   ``score = inv_rms * (v . q) / sqrt(d)`` (mathematically identical to
   ``(v_hat . q) / sqrt(d)`` with ``v_hat = v * inv_rms``);
3. after all scores are known, applies the FP32 softmax and streams the
   sources a second time to accumulate ``sum_j w_j * inv_rms_j * v_j``.

Normalised sources are never materialised in global memory.  Scores and
inverse-RMS values live in a small ``[BLOCK_S]`` register vector
(``S <= 8``).  The number of sources is compile-time specialised, matching
the ``S in {2, 3, 4, 5}`` counts of every layer (the zero active block at a
block's first layer is included as a source).
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from loop.contract import CONTRACT

_ALLOWED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)

_MAX_SOURCES = 8
_BLOCK_CHUNK = 1024
_NUM_WARPS = 4


@triton.jit
def _attnres_read_kernel(
    states_ptr,
    query_ptr,
    mixed_ptr,
    scores_ptr,
    weights_ptr,
    stride_state_token,
    stride_state_source,
    stride_mixed_token,
    stride_score_token,
    HIDDEN_SIZE: tl.constexpr,
    NUM_SOURCES: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_CHUNK: tl.constexpr,
    SCORE_SCALE: tl.constexpr,
    EPSILON: tl.constexpr,
    RETURN_DEBUG: tl.constexpr,
):
    token = tl.program_id(axis=0)

    src_offsets = tl.arange(0, BLOCK_S)
    src_mask = src_offsets < NUM_SOURCES

    scores = tl.zeros([BLOCK_S], dtype=tl.float32)
    inverse_rms = tl.zeros([BLOCK_S], dtype=tl.float32)

    # Per-source statistics.  The raw dot product does not need inv_rms, so
    # sum-of-squares and dot are accumulated in the same chunk sweep.
    for source_idx in tl.static_range(NUM_SOURCES):
        sum_squares_vec = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)
        dot_vec = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)

        for chunk_start in range(0, HIDDEN_SIZE, BLOCK_CHUNK):
            chunk_offsets = chunk_start + tl.arange(0, BLOCK_CHUNK)
            chunk_mask = chunk_offsets < HIDDEN_SIZE

            values = tl.load(
                states_ptr
                + token * stride_state_token
                + source_idx * stride_state_source
                + chunk_offsets,
                mask=chunk_mask,
                other=0.0,
            ).to(tl.float32)

            query_values = tl.load(
                query_ptr + chunk_offsets,
                mask=chunk_mask,
                other=0.0,
            ).to(tl.float32)

            sum_squares_vec += values * values
            dot_vec += values * query_values

        inv_rms = tl.rsqrt(
            tl.sum(sum_squares_vec, axis=0) / HIDDEN_SIZE + EPSILON
        )
        score = tl.sum(dot_vec, axis=0) * inv_rms * SCORE_SCALE

        is_source = src_offsets == source_idx
        scores = tl.where(is_source, score, scores)
        inverse_rms = tl.where(is_source, inv_rms, inverse_rms)

    # Numerically stable FP32 softmax over the source axis.  Invalid lanes
    # (BLOCK_S padding) are masked out of both the max and the sum.
    masked_scores = tl.where(src_mask, scores, -3.4028235e38)
    max_score = tl.max(masked_scores, axis=0)
    exp_scores = tl.exp(scores - max_score)
    exp_scores = tl.where(src_mask, exp_scores, 0.0)
    weights = exp_scores / tl.sum(exp_scores, axis=0)

    if RETURN_DEBUG:
        tl.store(
            scores_ptr + token * stride_score_token + src_offsets,
            scores,
            mask=src_mask,
        )
        tl.store(
            weights_ptr + token * stride_score_token + src_offsets,
            weights,
            mask=src_mask,
        )

    # Weighted mix: stream each source once more, chunk by chunk, and
    # accumulate w_j * inv_rms_j * v_j without materialising v_hat.
    for chunk_start in range(0, HIDDEN_SIZE, BLOCK_CHUNK):
        chunk_offsets = chunk_start + tl.arange(0, BLOCK_CHUNK)
        chunk_mask = chunk_offsets < HIDDEN_SIZE

        mixed_chunk = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)

        for source_idx in tl.static_range(NUM_SOURCES):
            is_source = src_offsets == source_idx
            weight = tl.sum(
                tl.where(is_source, weights, 0.0),
                axis=0,
            )
            inv_rms = tl.sum(
                tl.where(is_source, inverse_rms, 0.0),
                axis=0,
            )

            values = tl.load(
                states_ptr
                + token * stride_state_token
                + source_idx * stride_state_source
                + chunk_offsets,
                mask=chunk_mask,
                other=0.0,
            ).to(tl.float32)

            mixed_chunk += (weight * inv_rms) * values

        tl.store(
            mixed_ptr + token * stride_mixed_token + chunk_offsets,
            mixed_chunk,
            mask=chunk_mask,
        )


def attnres_read(
    visible_states: torch.Tensor,
    reader_query: torch.Tensor,
    epsilon: float = 1e-6,
    *,
    return_debug: bool = False,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Run the Triton current-depth AttnRes read.

    Parameters
    ----------
    visible_states:
        ``[T, S, 2304]`` FP16/BF16/FP32 CUDA tensor, contiguous along the
        hidden dimension.  ``1 <= S <= 8`` (the model uses 2-5).
    reader_query:
        ``[2304]`` tensor with the same dtype/device as ``visible_states``.
    epsilon:
        Positive RMSNorm epsilon.
    return_debug:
        When True, also return FP32 ``scores`` and ``weights`` of shape
        ``[T, S]``.

    Returns
    -------
    mixed_state ``[T, 2304]`` in the input dtype, or
    ``(mixed_state, scores, weights)`` when ``return_debug=True``.
    """
    _validate_inputs(visible_states, reader_query, epsilon)

    num_tokens, num_sources, hidden_size = visible_states.shape

    mixed = torch.empty(
        (num_tokens, hidden_size),
        device=visible_states.device,
        dtype=visible_states.dtype,
    )

    # Triton requires valid pointers even when debug outputs are unused.
    if return_debug:
        scores = torch.empty(
            (num_tokens, num_sources),
            device=visible_states.device,
            dtype=torch.float32,
        )
        weights = torch.empty(
            (num_tokens, num_sources),
            device=visible_states.device,
            dtype=torch.float32,
        )
    else:
        scores = mixed
        weights = mixed

    block_s = triton.next_power_of_2(num_sources)

    _attnres_read_kernel[(num_tokens,)](
        visible_states,
        reader_query,
        mixed,
        scores,
        weights,
        visible_states.stride(0),
        visible_states.stride(1),
        mixed.stride(0),
        scores.stride(0) if return_debug else 1,
        HIDDEN_SIZE=hidden_size,
        NUM_SOURCES=num_sources,
        BLOCK_S=block_s,
        BLOCK_CHUNK=_BLOCK_CHUNK,
        SCORE_SCALE=1.0 / math.sqrt(hidden_size),
        EPSILON=float(epsilon),
        RETURN_DEBUG=return_debug,
        num_warps=_NUM_WARPS,
    )

    if return_debug:
        return mixed, scores, weights
    return mixed


def _validate_inputs(
    visible_states: torch.Tensor,
    reader_query: torch.Tensor,
    epsilon: float,
) -> None:
    if not isinstance(visible_states, torch.Tensor):
        raise TypeError("visible_states must be a torch.Tensor")

    if not isinstance(reader_query, torch.Tensor):
        raise TypeError("reader_query must be a torch.Tensor")

    if not visible_states.is_cuda:
        raise ValueError("visible_states must be a CUDA tensor")

    if not reader_query.is_cuda:
        raise ValueError("reader_query must be a CUDA tensor")

    if visible_states.ndim != 3:
        raise ValueError(
            "visible_states must have shape [T, S, hidden_size]"
        )

    num_tokens, num_sources, hidden_size = visible_states.shape

    if num_tokens <= 0:
        raise ValueError("visible_states must contain at least one token")

    if num_sources <= 0:
        raise ValueError("visible_states must contain at least one source")

    if num_sources > _MAX_SOURCES:
        raise ValueError(
            f"num_sources must be <= {_MAX_SOURCES}, received {num_sources}"
        )

    if hidden_size != CONTRACT.hidden_size:
        raise ValueError(
            "visible_states hidden size must be "
            f"{CONTRACT.hidden_size}, received {hidden_size}"
        )

    if visible_states.dtype not in _ALLOWED_DTYPES:
        raise TypeError(
            "visible_states must use FP16, BF16 or FP32, "
            f"received {visible_states.dtype}"
        )

    if reader_query.ndim != 1:
        raise ValueError("reader_query must have shape [hidden_size]")

    if reader_query.shape[0] != hidden_size:
        raise ValueError(
            "reader_query length must match visible_states hidden size"
        )

    if reader_query.dtype != visible_states.dtype:
        raise TypeError(
            "reader_query and visible_states must use the same dtype"
        )

    if reader_query.device != visible_states.device:
        raise ValueError(
            "reader_query and visible_states must be on the same device"
        )

    if visible_states.stride(-1) != 1:
        raise ValueError(
            "visible_states must be contiguous along the hidden dimension"
        )

    if reader_query.stride(-1) != 1:
        raise ValueError(
            "reader_query must be contiguous along the hidden dimension"
        )

    if isinstance(epsilon, bool) or not isinstance(
        epsilon, (int, float)
    ):
        raise TypeError("epsilon must be a real scalar")

    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and greater than zero")


@triton.jit
def _attnres_stats_kernel(
    states_ptr,
    query_ptr,
    ss_partial_ptr,
    dot_partial_ptr,
    stride_state_token,
    stride_state_source,
    NUM_SOURCES: tl.constexpr,
    NUM_CHUNK_STRIDE: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_CHUNK: tl.constexpr,
):
    token = tl.program_id(axis=0)
    chunk_idx = tl.program_id(axis=1)

    chunk_offsets = chunk_idx * BLOCK_CHUNK + tl.arange(0, BLOCK_CHUNK)
    chunk_mask = chunk_offsets < HIDDEN_SIZE

    query_values = tl.load(
        query_ptr + chunk_offsets,
        mask=chunk_mask,
        other=0.0,
    ).to(tl.float32)

    for source_idx in tl.static_range(NUM_SOURCES):
        values = tl.load(
            states_ptr
            + token * stride_state_token
            + source_idx * stride_state_source
            + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)
        partial_base = (
            token * NUM_CHUNK_STRIDE + chunk_idx * NUM_SOURCES + source_idx
        )
        tl.store(
            ss_partial_ptr + partial_base,
            tl.sum(values * values, axis=0),
        )
        tl.store(
            dot_partial_ptr + partial_base,
            tl.sum(values * query_values, axis=0),
        )


@triton.jit
def _attnres_mix_kernel(
    states_ptr,
    ss_partial_ptr,
    dot_partial_ptr,
    mixed_ptr,
    scores_ptr,
    weights_ptr,
    stride_state_token,
    stride_state_source,
    stride_mixed_token,
    stride_score_token,
    HIDDEN_SIZE: tl.constexpr,
    NUM_SOURCES: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    NUM_CHUNK_STRIDE: tl.constexpr,
    BLOCK_CHUNK: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
    SCORE_SCALE: tl.constexpr,
    EPSILON: tl.constexpr,
    RETURN_DEBUG: tl.constexpr,
):
    token = tl.program_id(axis=0)
    chunk_idx = tl.program_id(axis=1)

    src_offsets = tl.arange(0, BLOCK_S)
    src_mask = src_offsets < NUM_SOURCES
    chunk_offsets = tl.arange(0, BLOCK_C)
    chunk_mask = chunk_offsets < NUM_CHUNKS

    partial_mask = chunk_mask[:, None] & src_mask[None, :]
    partial_ptrs = (
        token * NUM_CHUNK_STRIDE
        + chunk_offsets[:, None] * NUM_SOURCES
        + src_offsets[None, :]
    )
    ss_tile = tl.load(
        ss_partial_ptr + partial_ptrs, mask=partial_mask, other=0.0
    )
    dot_tile = tl.load(
        dot_partial_ptr + partial_ptrs, mask=partial_mask, other=0.0
    )

    inverse_rms = tl.rsqrt(
        tl.sum(ss_tile, axis=0) / HIDDEN_SIZE + EPSILON
    )
    scores = tl.sum(dot_tile, axis=0) * inverse_rms * SCORE_SCALE

    masked_scores = tl.where(src_mask, scores, -3.4028235e38)
    max_score = tl.max(masked_scores, axis=0)
    exp_scores = tl.where(src_mask, tl.exp(scores - max_score), 0.0)
    weights = exp_scores / tl.sum(exp_scores, axis=0)

    if RETURN_DEBUG and chunk_idx == 0:
        tl.store(
            scores_ptr + token * stride_score_token + src_offsets,
            scores,
            mask=src_mask,
        )
        tl.store(
            weights_ptr + token * stride_score_token + src_offsets,
            weights,
            mask=src_mask,
        )

    hidden_offsets = chunk_idx * BLOCK_CHUNK + tl.arange(0, BLOCK_CHUNK)
    hidden_mask = hidden_offsets < HIDDEN_SIZE
    mixed_chunk = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)

    for source_idx in tl.static_range(NUM_SOURCES):
        is_source = src_offsets == source_idx
        weight = tl.sum(tl.where(is_source, weights, 0.0), axis=0)
        inv = tl.sum(tl.where(is_source, inverse_rms, 0.0), axis=0)
        values = tl.load(
            states_ptr
            + token * stride_state_token
            + source_idx * stride_state_source
            + hidden_offsets,
            mask=hidden_mask,
            other=0.0,
        ).to(tl.float32)
        mixed_chunk += (weight * inv) * values

    tl.store(
        mixed_ptr + token * stride_mixed_token + hidden_offsets,
        mixed_chunk,
        mask=hidden_mask,
    )


def attnres_read_chunked(
    visible_states: torch.Tensor,
    reader_query: torch.Tensor,
    epsilon: float = 1e-6,
    *,
    return_debug: bool = False,
    chunk_size: int = 512,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chunk-parallel AttnRes read (stats kernel + mix kernel).

    Parallelism is ``T * ceil(D/chunk_size)`` programs per pass instead
    of ``T``, which helps small-T latency.  Numerics match
    `attnres_read` up to reduction order.
    """
    _validate_inputs(visible_states, reader_query, epsilon)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    num_tokens, num_sources, hidden_size = visible_states.shape
    num_chunks = triton.cdiv(hidden_size, chunk_size)
    chunk_stride = num_chunks * num_sources

    mixed = torch.empty(
        (num_tokens, hidden_size),
        device=visible_states.device,
        dtype=visible_states.dtype,
    )
    if return_debug:
        scores = torch.empty(
            (num_tokens, num_sources),
            device=visible_states.device,
            dtype=torch.float32,
        )
        weights = torch.empty_like(scores)
    else:
        scores = mixed
        weights = mixed

    ss_partial = torch.empty(
        (num_tokens, chunk_stride),
        device=visible_states.device,
        dtype=torch.float32,
    )
    dot_partial = torch.empty_like(ss_partial)

    grid = (num_tokens, num_chunks)
    _attnres_stats_kernel[grid](
        visible_states,
        reader_query,
        ss_partial,
        dot_partial,
        visible_states.stride(0),
        visible_states.stride(1),
        NUM_SOURCES=num_sources,
        NUM_CHUNK_STRIDE=chunk_stride,
        HIDDEN_SIZE=hidden_size,
        BLOCK_CHUNK=chunk_size,
    )
    _attnres_mix_kernel[grid](
        visible_states,
        ss_partial,
        dot_partial,
        mixed,
        scores,
        weights,
        visible_states.stride(0),
        visible_states.stride(1),
        mixed.stride(0),
        scores.stride(0) if return_debug else 1,
        HIDDEN_SIZE=hidden_size,
        NUM_SOURCES=num_sources,
        NUM_CHUNKS=num_chunks,
        NUM_CHUNK_STRIDE=chunk_stride,
        BLOCK_CHUNK=chunk_size,
        BLOCK_S=triton.next_power_of_2(num_sources),
        BLOCK_C=triton.next_power_of_2(num_chunks),
        SCORE_SCALE=1.0 / math.sqrt(hidden_size),
        EPSILON=float(epsilon),
        RETURN_DEBUG=return_debug,
        num_warps=4,
    )

    if return_debug:
        return mixed, scores, weights
    return mixed


__all__ = ["attnres_read", "attnres_read_chunked"]


