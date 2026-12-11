"""Fused loop-QKV projection + packed post-processing (decode-oriented).

One program per (token, head vector) computes a single Q/K/V head:
RMS-scaled projection over the 2304 input dimension, then the
post-processing epilogue in-register -- per-head L2 clipping for Q/K,
per-head RMSNorm (with optional learned weight) for V.  This avoids
materialising the packed ``[T, 5120]`` tensor and a second kernel launch
for post-processing.  Intended for small-T decode; large-T prefill
should prefer the GEMM + postprocess pair.
"""

from __future__ import annotations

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
_HEAD_DIM = CONTRACT.head_dimension
_NUM_Q_HEADS = CONTRACT.num_query_heads
_NUM_KV_HEADS = CONTRACT.num_key_value_heads
_NUM_VECTORS = _NUM_Q_HEADS + 2 * _NUM_KV_HEADS
_BLOCK_K = 128
_NUM_WARPS = 4


@triton.jit
def _fused_qkv_postprocess_kernel(
    mixed_ptr,
    inverse_rms_ptr,
    norm_q_ptr,
    norm_k_ptr,
    norm_v_ptr,
    weight_q_ptr,
    weight_k_ptr,
    weight_v_ptr,
    v_rms_weight_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    stride_mixed_token,
    stride_mixed_stream,
    stride_wq_row,
    stride_wk_row,
    stride_wv_row,
    stride_q_token,
    stride_q_head,
    stride_k_token,
    stride_k_head,
    stride_v_token,
    stride_v_head,
    HIDDEN_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CLIP_THRESHOLD: tl.constexpr,
    EPSILON: tl.constexpr,
    USE_V_WEIGHT: tl.constexpr,
):
    token = tl.program_id(axis=0)
    vector_id = tl.program_id(axis=1)

    is_q = vector_id < NUM_Q_HEADS
    is_k = (vector_id >= NUM_Q_HEADS) & (
        vector_id < NUM_Q_HEADS + NUM_KV_HEADS
    )
    stream = tl.where(is_q, 0, tl.where(is_k, 1, 2))
    head = tl.where(
        is_q,
        vector_id,
        tl.where(is_k, vector_id - NUM_Q_HEADS, vector_id - NUM_Q_HEADS - NUM_KV_HEADS),
    )

    inv_rms = tl.load(
        inverse_rms_ptr + token * 3 + stream
    ).to(tl.float32)

    out_offsets = head * HEAD_DIM + tl.arange(0, BLOCK_D)
    out_mask = tl.arange(0, BLOCK_D) < HEAD_DIM

    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    for k_start in range(0, HIDDEN_SIZE, BLOCK_K):
        k_offsets = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offsets < HIDDEN_SIZE

        x_values = tl.load(
            mixed_ptr
            + token * stride_mixed_token
            + stream * stride_mixed_stream
            + k_offsets,
            mask=k_mask,
            other=0.0,
        ).to(tl.float32)

        if is_q:
            norm_values = tl.load(
                norm_q_ptr + k_offsets, mask=k_mask, other=0.0
            ).to(tl.float32)
            weight_tile = tl.load(
                weight_q_ptr
                + k_offsets[:, None] * stride_wq_row
                + out_offsets[None, :],
                mask=k_mask[:, None] & out_mask[None, :],
                other=0.0,
            )
        elif is_k:
            norm_values = tl.load(
                norm_k_ptr + k_offsets, mask=k_mask, other=0.0
            ).to(tl.float32)
            weight_tile = tl.load(
                weight_k_ptr
                + k_offsets[:, None] * stride_wk_row
                + out_offsets[None, :],
                mask=k_mask[:, None] & out_mask[None, :],
                other=0.0,
            )
        else:
            norm_values = tl.load(
                norm_v_ptr + k_offsets, mask=k_mask, other=0.0
            ).to(tl.float32)
            weight_tile = tl.load(
                weight_v_ptr
                + k_offsets[:, None] * stride_wv_row
                + out_offsets[None, :],
                mask=k_mask[:, None] & out_mask[None, :],
                other=0.0,
            )

        normalised = x_values * norm_values * inv_rms
        acc += tl.sum(
            weight_tile.to(tl.float32) * normalised[:, None], axis=0
        )

    if is_q or is_k:
        norm = tl.sqrt(tl.sum(acc * acc, axis=0))
        scale = tl.minimum(
            1.0, CLIP_THRESHOLD / tl.maximum(norm, EPSILON)
        )
        result = acc * scale
        if is_q:
            tl.store(
                q_out_ptr
                + token * stride_q_token
                + head * stride_q_head
                + tl.arange(0, BLOCK_D),
                result,
                mask=out_mask,
            )
        else:
            tl.store(
                k_out_ptr
                + token * stride_k_token
                + head * stride_k_head
                + tl.arange(0, BLOCK_D),
                result,
                mask=out_mask,
            )
    else:
        mean_square = tl.sum(acc * acc, axis=0) / HEAD_DIM
        result = acc * tl.rsqrt(mean_square + EPSILON)
        if USE_V_WEIGHT:
            v_weight = tl.load(
                v_rms_weight_ptr + tl.arange(0, BLOCK_D),
                mask=out_mask,
                other=0.0,
            ).to(tl.float32)
            result = result * v_weight
        tl.store(
            v_out_ptr
            + token * stride_v_token
            + head * stride_v_head
            + tl.arange(0, BLOCK_D),
            result,
            mask=out_mask,
        )


def fused_qkv_projection_postprocess(
    mixed_qkv: torch.Tensor,
    inverse_rms: torch.Tensor,
    norm_weight_q: torch.Tensor,
    norm_weight_k: torch.Tensor,
    norm_weight_v: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    weight_v: torch.Tensor,
    v_rms_weight: torch.Tensor | None = None,
    clip_threshold: float = 22.627416610717773,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project the three gated streams and apply packed post-processing.

    ``mixed_qkv: [T, 3, 2304]``, ``inverse_rms: [T, 3]`` FP32, per-stream
    norm weights ``[2304]``, weights in mathematical layout
    ``[2304, 3072]`` / ``[2304, 1024]``.  Returns Q ``[T,24,128]``,
    K ``[T,8,128]``, V ``[T,8,128]`` in the input dtype.
    """
    _validate_inputs(
        mixed_qkv,
        inverse_rms,
        norm_weight_q,
        norm_weight_k,
        norm_weight_v,
        weight_q,
        weight_k,
        weight_v,
        v_rms_weight,
        clip_threshold,
        epsilon,
    )

    num_tokens = mixed_qkv.shape[0]
    q_out = torch.empty(
        (num_tokens, _NUM_Q_HEADS, _HEAD_DIM),
        device=mixed_qkv.device,
        dtype=mixed_qkv.dtype,
    )
    k_out = torch.empty(
        (num_tokens, _NUM_KV_HEADS, _HEAD_DIM),
        device=mixed_qkv.device,
        dtype=mixed_qkv.dtype,
    )
    v_out = torch.empty_like(k_out)

    if v_rms_weight is not None:
        kernel_v_weight = v_rms_weight.contiguous()
        use_v_weight = True
    else:
        kernel_v_weight = torch.empty(
            1, device=mixed_qkv.device, dtype=mixed_qkv.dtype
        )
        use_v_weight = False

    _fused_qkv_postprocess_kernel[(num_tokens, _NUM_VECTORS)](
        mixed_qkv,
        inverse_rms,
        norm_weight_q,
        norm_weight_k,
        norm_weight_v,
        weight_q,
        weight_k,
        weight_v,
        kernel_v_weight,
        q_out,
        k_out,
        v_out,
        mixed_qkv.stride(0),
        mixed_qkv.stride(1),
        weight_q.stride(0),
        weight_k.stride(0),
        weight_v.stride(0),
        q_out.stride(0),
        q_out.stride(1),
        k_out.stride(0),
        k_out.stride(1),
        v_out.stride(0),
        v_out.stride(1),
        HIDDEN_SIZE=_HIDDEN_SIZE,
        HEAD_DIM=_HEAD_DIM,
        NUM_Q_HEADS=_NUM_Q_HEADS,
        NUM_KV_HEADS=_NUM_KV_HEADS,
        BLOCK_K=_BLOCK_K,
        BLOCK_D=triton.next_power_of_2(_HEAD_DIM),
        CLIP_THRESHOLD=float(clip_threshold),
        EPSILON=float(epsilon),
        USE_V_WEIGHT=use_v_weight,
        num_warps=_NUM_WARPS,
    )
    return q_out, k_out, v_out


def _validate_inputs(
    mixed_qkv,
    inverse_rms,
    norm_q,
    norm_k,
    norm_v,
    weight_q,
    weight_k,
    weight_v,
    v_rms_weight,
    clip_threshold,
    epsilon,
):
    tensors = {
        "mixed_qkv": mixed_qkv,
        "inverse_rms": inverse_rms,
        "norm_weight_q": norm_q,
        "norm_weight_k": norm_k,
        "norm_weight_v": norm_v,
        "weight_q": weight_q,
        "weight_k": weight_k,
        "weight_v": weight_v,
    }
    if v_rms_weight is not None:
        tensors["v_rms_weight"] = v_rms_weight
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if not tensor.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor")
        if tensor.stride(-1) != 1:
            raise ValueError(
                f"{name} must be contiguous along its last dimension"
            )

    if mixed_qkv.ndim != 3 or tuple(mixed_qkv.shape[1:]) != (3, _HIDDEN_SIZE):
        raise ValueError("mixed_qkv must have shape [T, 3, 2304]")
    if mixed_qkv.shape[0] <= 0:
        raise ValueError("mixed_qkv must contain at least one token")
    if mixed_qkv.dtype not in _ALLOWED_DTYPES:
        raise TypeError(
            f"mixed_qkv must use FP16/BF16/FP32, received {mixed_qkv.dtype}"
        )
    num_tokens = mixed_qkv.shape[0]
    if tuple(inverse_rms.shape) != (num_tokens, 3):
        raise ValueError("inverse_rms must have shape [T, 3]")
    if inverse_rms.dtype != torch.float32:
        raise TypeError("inverse_rms must be FP32")

    for name, tensor in tensors.items():
        if tensor.device != mixed_qkv.device:
            raise ValueError(f"{name} must be on the same device")
        if name != "inverse_rms" and tensor.dtype != mixed_qkv.dtype:
            raise TypeError(f"{name} must use the same dtype as mixed_qkv")

    for name, norm in (("norm_q", norm_q), ("norm_k", norm_k), ("norm_v", norm_v)):
        if tuple(norm.shape) != (_HIDDEN_SIZE,):
            raise ValueError(f"{name} must have shape [{_HIDDEN_SIZE}]")
    expected_weights = (
        ("weight_q", weight_q, CONTRACT.q_width),
        ("weight_k", weight_k, CONTRACT.k_width),
        ("weight_v", weight_v, CONTRACT.v_width),
    )
    for name, weight, width in expected_weights:
        if tuple(weight.shape) != (_HIDDEN_SIZE, width):
            raise ValueError(
                f"{name} must have shape [{_HIDDEN_SIZE}, {width}]"
            )
    if v_rms_weight is not None and tuple(v_rms_weight.shape) != (_HEAD_DIM,):
        raise ValueError(f"v_rms_weight must have shape [{_HEAD_DIM}]")
    if clip_threshold <= 0:
        raise ValueError("clip_threshold must be positive")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")


__all__ = ["fused_qkv_projection_postprocess"]
