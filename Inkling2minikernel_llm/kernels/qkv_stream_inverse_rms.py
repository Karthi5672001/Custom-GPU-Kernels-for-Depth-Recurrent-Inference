"""Triton kernel for post-gate Q/K/V inverse-RMS statistics.

For each ``(token, stream)`` computes the FP32 inverse RMS of the gated
mixed stream, returning ``[T, 3]``.  Learned RMSNorm weights are *not*
applied here; they are applied inside the loop-aware QKV projection
(Milestone 12), matching the validated baseline decomposition.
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

_HIDDEN_SIZE = CONTRACT.hidden_size
_NUM_QKV_STREAMS = 3
_BLOCK_CHUNK = 1024
_NUM_WARPS = 4


@triton.jit
def _qkv_stream_inverse_rms_kernel(
    streams_ptr,
    inverse_rms_ptr,
    stride_stream_token,
    stride_stream_stream,
    stride_out_token,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_CHUNK: tl.constexpr,
    EPSILON: tl.constexpr,
):
    token = tl.program_id(axis=0)
    stream = tl.program_id(axis=1)

    sum_squares_vec = tl.zeros([BLOCK_CHUNK], dtype=tl.float32)
    base = streams_ptr + token * stride_stream_token + stream * stride_stream_stream

    for chunk_start in range(0, HIDDEN_SIZE, BLOCK_CHUNK):
        chunk_offsets = chunk_start + tl.arange(0, BLOCK_CHUNK)
        chunk_mask = chunk_offsets < HIDDEN_SIZE
        values = tl.load(
            base + chunk_offsets,
            mask=chunk_mask,
            other=0.0,
        ).to(tl.float32)
        sum_squares_vec += values * values

    inverse_rms = tl.rsqrt(
        tl.sum(sum_squares_vec, axis=0) / HIDDEN_SIZE + EPSILON
    )
    tl.store(inverse_rms_ptr + token * stride_out_token + stream, inverse_rms)


def qkv_stream_inverse_rms(
    mixed_streams: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """FP32 inverse-RMS per token and Q/K/V stream.

    ``mixed_streams: [T, 3, 2304]`` → ``[T, 3]`` FP32, streams in
    Q/K/V order.  Weight-free; learned weights apply at projection time.
    """
    _validate_inputs(mixed_streams, epsilon)

    num_tokens = mixed_streams.shape[0]
    output = torch.empty(
        (num_tokens, _NUM_QKV_STREAMS),
        device=mixed_streams.device,
        dtype=torch.float32,
    )

    _qkv_stream_inverse_rms_kernel[(num_tokens, _NUM_QKV_STREAMS)](
        mixed_streams,
        output,
        mixed_streams.stride(0),
        mixed_streams.stride(1),
        output.stride(0),
        HIDDEN_SIZE=_HIDDEN_SIZE,
        BLOCK_CHUNK=_BLOCK_CHUNK,
        EPSILON=float(epsilon),
        num_warps=_NUM_WARPS,
    )
    return output


def _validate_inputs(mixed_streams: torch.Tensor, epsilon: float) -> None:
    if not isinstance(mixed_streams, torch.Tensor):
        raise TypeError("mixed_streams must be a torch.Tensor")
    if not mixed_streams.is_cuda:
        raise ValueError("mixed_streams must be a CUDA tensor")
    if mixed_streams.ndim != 3:
        raise ValueError(
            "mixed_streams must have shape [T, 3, hidden_size]"
        )
    num_tokens, num_streams, hidden_size = mixed_streams.shape
    if num_tokens <= 0:
        raise ValueError("mixed_streams must contain at least one token")
    if num_streams != _NUM_QKV_STREAMS:
        raise ValueError(
            f"mixed_streams must have {_NUM_QKV_STREAMS} streams (Q, K, V), "
            f"received {num_streams}"
        )
    if hidden_size != _HIDDEN_SIZE:
        raise ValueError(
            f"hidden size must be {_HIDDEN_SIZE}, received {hidden_size}"
        )
    if mixed_streams.dtype not in _ALLOWED_DTYPES:
        raise TypeError(
            "mixed_streams must use FP16, BF16 or FP32, "
            f"received {mixed_streams.dtype}"
        )
    if mixed_streams.stride(-1) != 1:
        raise ValueError(
            "mixed_streams must be contiguous along the hidden dimension"
        )
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise TypeError("epsilon must be a real scalar")
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and greater than zero")


__all__ = ["qkv_stream_inverse_rms"]
