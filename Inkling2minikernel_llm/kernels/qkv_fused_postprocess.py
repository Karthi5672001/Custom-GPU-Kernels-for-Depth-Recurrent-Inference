"""Fused loop-QKV projection + packed post-processing (blocked GEMM).

One program per (token block, head vector) computes a 32-token x
128-wide tile (exactly one head) via tensor-core GEMM over the 2304
input dimension, then applies the post-processing epilogue
in-register -- per-head L2 clipping for Q/K, per-head RMSNorm (with
optional learned weight) for V.  Aligning the output tile to one head
keeps weight-tile reuse across tokens (unlike a per-token GEMV) while
still resolving the head norms in the epilogue, avoiding the packed
``[T, 5120]`` round-trip and the second postprocess launch.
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
_BLOCK_TOKENS = 32
_NUM_WARPS = 8

# T=1 split-K path (see _fused_qkv_postprocess_split_kernel).  At T=1
# the dense kernel is a 32-program launch with a 31/32-masked dot;
# splitting K raises parallelism to NUM_VECTORS * SPLITS programs.
_T1_SPLIT_ENABLED = True
# Swept at T=1 (real shapes): 52-57 us across splits {4,9,18} x warps
# {4,8}; block_k=256 exceeds SMEM.  Best measured: splits=18, warps=8.
_T1_SPLITS = 18
_T1_BLOCK_K = 128
_T1_WARPS = 8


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
    NUM_TOKENS_LOADED: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CLIP_THRESHOLD: tl.constexpr,
    EPSILON: tl.constexpr,
    USE_V_WEIGHT: tl.constexpr,
):
    token_block = tl.program_id(axis=0)
    vector_id = tl.program_id(axis=1)

    is_q = vector_id < NUM_Q_HEADS
    is_k = (vector_id >= NUM_Q_HEADS) & (
        vector_id < NUM_Q_HEADS + NUM_KV_HEADS
    )
    stream = tl.where(is_q, 0, tl.where(is_k, 1, 2))
    head = tl.where(
        is_q,
        vector_id,
        tl.where(
            is_k,
            vector_id - NUM_Q_HEADS,
            vector_id - NUM_Q_HEADS - NUM_KV_HEADS,
        ),
    )

    token_offsets = token_block * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = token_offsets < NUM_TOKENS_LOADED
    out_offsets = head * HEAD_DIM + tl.arange(0, BLOCK_D)
    out_mask = tl.arange(0, BLOCK_D) < HEAD_DIM

    inv_rms = tl.load(
        inverse_rms_ptr + token_offsets * 3 + stream,
        mask=token_mask,
        other=0.0,
    ).to(tl.float32)

    acc = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)

    for k_start in range(0, HIDDEN_SIZE, BLOCK_K):
        k_offsets = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offsets < HIDDEN_SIZE

        x_tile = tl.load(
            mixed_ptr
            + token_offsets[:, None] * stride_mixed_token
            + stream * stride_mixed_stream
            + k_offsets[None, :],
            mask=token_mask[:, None] & k_mask[None, :],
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

        normalised = (
            x_tile * norm_values[None, :] * inv_rms[:, None]
        ).to(weight_tile.dtype)
        acc = tl.dot(normalised, weight_tile, acc)

    if is_q or is_k:
        norms = tl.sqrt(tl.sum(acc * acc, axis=1))
        scales = tl.minimum(
            1.0, CLIP_THRESHOLD / tl.maximum(norms, EPSILON)
        )
        result = acc * scales[:, None]
        if is_q:
            tl.store(
                q_out_ptr
                + token_offsets[:, None] * stride_q_token
                + head * stride_q_head
                + tl.arange(0, BLOCK_D)[None, :],
                result,
                mask=token_mask[:, None] & out_mask[None, :],
            )
        else:
            tl.store(
                k_out_ptr
                + token_offsets[:, None] * stride_k_token
                + head * stride_k_head
                + tl.arange(0, BLOCK_D)[None, :],
                result,
                mask=token_mask[:, None] & out_mask[None, :],
            )
    else:
        mean_square = tl.sum(acc * acc, axis=1) / HEAD_DIM
        result = acc * tl.rsqrt(mean_square + EPSILON)[:, None]
        if USE_V_WEIGHT:
            v_weight = tl.load(
                v_rms_weight_ptr + tl.arange(0, BLOCK_D),
                mask=out_mask,
                other=0.0,
            ).to(tl.float32)
            result = result * v_weight[None, :]
        tl.store(
            v_out_ptr
            + token_offsets[:, None] * stride_v_token
            + head * stride_v_head
            + tl.arange(0, BLOCK_D)[None, :],
            result,
            mask=token_mask[:, None] & out_mask[None, :],
        )


@triton.jit
def _fused_qkv_postprocess_split_kernel(
    mixed_ptr,
    inverse_rms_ptr,
    norm_q_ptr,
    norm_k_ptr,
    norm_v_ptr,
    weight_q_ptr,
    weight_k_ptr,
    weight_v_ptr,
    qs_ptr,
    sc_ptr,
    mn_ptr,
    d_ptr,
    dmin_ptr,
    part_ptr,
    stride_mixed_stream,
    stride_wq_row,
    stride_wk_row,
    stride_wv_row,
    stride_qs_row,
    stride_sc_row,
    stride_mn_row,
    stride_d_row,
    stride_dmin_row,
    stride_part_split,
    stride_part_vec,
    HIDDEN_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLITS: tl.constexpr,
    WEIGHTS_Q4K: tl.constexpr,
):
    # T=1 split-K GEMV: at T=1 the dense kernel launches only
    # NUM_VECTORS programs (32) on 170 SMs with a 31/32-masked dot.
    # Here each (vector, K-split) program accumulates its slice with
    # FMA; a separate epilogue reduces splits in fixed order and
    # applies clip / V-RMS.
    vector_id = tl.program_id(axis=0)
    k_split = tl.program_id(axis=1)

    is_q = vector_id < NUM_Q_HEADS
    is_k = (vector_id >= NUM_Q_HEADS) & (
        vector_id < NUM_Q_HEADS + NUM_KV_HEADS
    )
    stream = tl.where(is_q, 0, tl.where(is_k, 1, 2))
    head = tl.where(
        is_q,
        vector_id,
        tl.where(
            is_k,
            vector_id - NUM_Q_HEADS,
            vector_id - NUM_Q_HEADS - NUM_KV_HEADS,
        ),
    )

    out_offsets = head * HEAD_DIM + tl.arange(0, BLOCK_D)
    out_mask = tl.arange(0, BLOCK_D) < HEAD_DIM
    inv_rms = tl.load(
        inverse_rms_ptr + stream
    ).to(tl.float32)

    blocks_per_split = (HIDDEN_SIZE + SPLITS - 1) // SPLITS
    k_start = k_split * blocks_per_split
    k_end = tl.minimum(k_start + blocks_per_split, HIDDEN_SIZE)

    m_offsets = tl.arange(0, 16)
    acc = tl.zeros([16, BLOCK_D], dtype=tl.float32)
    acc_t = tl.zeros([BLOCK_D, 16], dtype=tl.float32)
    if WEIGHTS_Q4K:
        # Q4_K weight stream: stacked rows are q, k, v in output order,
        # so the stream base selects the slice.  One 256-value
        # super-block spans two BLOCK_K=128 steps (half 0/1); within a
        # half, chunk c holds sub-block 2c in its low nibble and 2c+1 in
        # its high nibble, so low/high are accumulated as two K=64 dots
        # against x gathered at c*64 + l / c*64 + 32 + l.
        stream_base = tl.where(
            is_q,
            0,
            tl.where(
                is_k,
                NUM_Q_HEADS * HEAD_DIM,
                (NUM_Q_HEADS + NUM_KV_HEADS) * HEAD_DIM,
            ),
        )
        rows = stream_base + out_offsets
        chunk2 = tl.arange(0, 2)
        lane = tl.arange(0, 32)
        for kk in range(k_start, k_end, BLOCK_K):
            blk = kk // 256
            half = (kk % 256) // BLOCK_K
            if is_q:
                norm_even = tl.load(
                    norm_q_ptr + kk + chunk2[:, None] * 64 + lane[None, :]
                ).to(tl.float32)
                norm_odd = tl.load(
                    norm_q_ptr + kk + chunk2[:, None] * 64 + 32 + lane[None, :]
                ).to(tl.float32)
            elif is_k:
                norm_even = tl.load(
                    norm_k_ptr + kk + chunk2[:, None] * 64 + lane[None, :]
                ).to(tl.float32)
                norm_odd = tl.load(
                    norm_k_ptr + kk + chunk2[:, None] * 64 + 32 + lane[None, :]
                ).to(tl.float32)
            else:
                norm_even = tl.load(
                    norm_v_ptr + kk + chunk2[:, None] * 64 + lane[None, :]
                ).to(tl.float32)
                norm_odd = tl.load(
                    norm_v_ptr + kk + chunk2[:, None] * 64 + 32 + lane[None, :]
                ).to(tl.float32)
            db = tl.load(
                d_ptr + rows * stride_d_row + blk, mask=out_mask, other=0.0
            ).to(tl.float32)
            dmb = tl.load(
                dmin_ptr + rows * stride_dmin_row + blk,
                mask=out_mask,
                other=0.0,
            ).to(tl.float32)
            sc4 = tl.load(
                sc_ptr
                + rows[:, None] * stride_sc_row
                + blk * 8
                + half * 4
                + tl.arange(0, 4)[None, :],
                mask=out_mask[:, None],
                other=0,
            ).to(tl.float32)
            mn4 = tl.load(
                mn_ptr
                + rows[:, None] * stride_mn_row
                + blk * 8
                + half * 4
                + tl.arange(0, 4)[None, :],
                mask=out_mask[:, None],
                other=0,
            ).to(tl.float32)
            sc_lo, sc_hi = tl.split(tl.reshape(sc4, (BLOCK_D, 2, 2)))
            mn_lo, mn_hi = tl.split(tl.reshape(mn4, (BLOCK_D, 2, 2)))
            q = tl.load(
                qs_ptr
                + rows[:, None] * stride_qs_row
                + blk * 128
                + half * 64
                + tl.arange(0, 64)[None, :],
                mask=out_mask[:, None],
                other=0,
            )
            q2 = tl.reshape(q, (BLOCK_D, 2, 32))
            w_lo = (q2 & 0xF).to(tl.float32) * (
                db[:, None] * sc_lo
            )[:, :, None] - (dmb[:, None] * mn_lo)[:, :, None]
            w_hi = (q2 >> 4).to(tl.float32) * (
                db[:, None] * sc_hi
            )[:, :, None] - (dmb[:, None] * mn_hi)[:, :, None]

            x_even = tl.load(
                mixed_ptr
                + stream * stride_mixed_stream
                + kk
                + chunk2[:, None] * 64
                + lane[None, :]
            ).to(tl.float32)
            x_odd = tl.load(
                mixed_ptr
                + stream * stride_mixed_stream
                + kk
                + chunk2[:, None] * 64
                + 32
                + lane[None, :]
            ).to(tl.float32)
            xe = tl.reshape(x_even * norm_even * inv_rms, (64,))
            xo = tl.reshape(x_odd * norm_odd * inv_rms, (64,))
            xe_tile = tl.where(
                m_offsets[None, :] == 0, xe[:, None], 0.0
            ).to(tl.bfloat16)
            xo_tile = tl.where(
                m_offsets[None, :] == 0, xo[:, None], 0.0
            ).to(tl.bfloat16)
            acc_t = tl.dot(
                tl.reshape(w_lo, (BLOCK_D, 64)).to(tl.bfloat16),
                xe_tile,
                acc_t,
            )
            acc_t = tl.dot(
                tl.reshape(w_hi, (BLOCK_D, 64)).to(tl.bfloat16),
                xo_tile,
                acc_t,
            )
    else:
        for kk in range(k_start, k_end, BLOCK_K):
            k_offsets = kk + tl.arange(0, BLOCK_K)
            k_mask = k_offsets < k_end
            x_tile = tl.load(
                mixed_ptr
                + stream * stride_mixed_stream
                + k_offsets,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            if is_q:
                norm_values = tl.load(
                    norm_q_ptr + k_offsets, mask=k_mask, other=0.0
                ).to(tl.float32)
                w = tl.load(
                    weight_q_ptr
                    + k_offsets[:, None] * stride_wq_row
                    + out_offsets[None, :],
                    mask=k_mask[:, None] & out_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            elif is_k:
                norm_values = tl.load(
                    norm_k_ptr + k_offsets, mask=k_mask, other=0.0
                ).to(tl.float32)
                w = tl.load(
                    weight_k_ptr
                    + k_offsets[:, None] * stride_wk_row
                    + out_offsets[None, :],
                    mask=k_mask[:, None] & out_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            else:
                norm_values = tl.load(
                    norm_v_ptr + k_offsets, mask=k_mask, other=0.0
                ).to(tl.float32)
                w = tl.load(
                    weight_v_ptr
                    + k_offsets[:, None] * stride_wv_row
                    + out_offsets[None, :],
                    mask=k_mask[:, None] & out_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            normalised = x_tile * norm_values * inv_rms
            # Row 0 carries the single token; the M=16 tile feeds tensor
            # cores (the 16x redundant compute is free -- memory-bound).
            x_rows = tl.where(
                m_offsets[:, None] == 0, normalised[None, :], 0.0
            )
            acc = tl.dot(x_rows.to(w.dtype), w, acc)

        row0 = tl.sum(
            tl.where(m_offsets[:, None] == 0, acc, 0.0), axis=0
        )
    if WEIGHTS_Q4K:
        row0 = tl.sum(
            tl.where(m_offsets[None, :] == 0, acc_t, 0.0), axis=1
        )
    tl.store(
        part_ptr
        + k_split * stride_part_split
        + vector_id * stride_part_vec
        + tl.arange(0, BLOCK_D),
        row0,
        mask=out_mask,
    )


@triton.jit
def _fused_qkv_postprocess_epilogue_kernel(
    part_ptr,
    v_rms_weight_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    stride_part_split,
    stride_part_vec,
    stride_q_head,
    stride_k_head,
    stride_v_head,
    HEAD_DIM: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLITS: tl.constexpr,
    CLIP_THRESHOLD: tl.constexpr,
    EPSILON: tl.constexpr,
    USE_V_WEIGHT: tl.constexpr,
):
    vector_id = tl.program_id(axis=0)
    is_q = vector_id < NUM_Q_HEADS
    is_k = (vector_id >= NUM_Q_HEADS) & (
        vector_id < NUM_Q_HEADS + NUM_KV_HEADS
    )
    head = tl.where(
        is_q,
        vector_id,
        tl.where(
            is_k,
            vector_id - NUM_Q_HEADS,
            vector_id - NUM_Q_HEADS - NUM_KV_HEADS,
        ),
    )
    d_offsets = tl.arange(0, BLOCK_D)
    out_mask = d_offsets < HEAD_DIM

    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for s in tl.static_range(SPLITS):
        acc += tl.load(
            part_ptr
            + s * stride_part_split
            + vector_id * stride_part_vec
            + d_offsets,
            mask=out_mask,
            other=0.0,
        )

    if is_q or is_k:
        norms = tl.sqrt(tl.sum(acc * acc, axis=0))
        scales = tl.minimum(
            1.0, CLIP_THRESHOLD / tl.maximum(norms, EPSILON)
        )
        result = acc * scales
        if is_q:
            tl.store(
                q_out_ptr + head * stride_q_head + d_offsets,
                result,
                mask=out_mask,
            )
        else:
            tl.store(
                k_out_ptr + head * stride_k_head + d_offsets,
                result,
                mask=out_mask,
            )
    else:
        mean_square = tl.sum(acc * acc, axis=0) / HEAD_DIM
        result = acc * tl.rsqrt(mean_square + EPSILON)
        if USE_V_WEIGHT:
            v_weight = tl.load(
                v_rms_weight_ptr + d_offsets, mask=out_mask, other=0.0
            ).to(tl.float32)
            result = result * v_weight
        tl.store(
            v_out_ptr + head * stride_v_head + d_offsets,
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
    qkv_q4k: tuple[torch.Tensor, ...] | None = None,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
    v_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project the three gated streams and apply packed post-processing.

    ``mixed_qkv: [T, 3, 2304]``, ``inverse_rms: [T, 3]`` FP32, per-stream
    norm weights ``[2304]``, weights in mathematical layout
    ``[2304, 3072]`` / ``[2304, 1024]``.  Returns Q ``[T,24,128]``,
    K ``[T,8,128]``, V ``[T,8,128]`` in the input dtype.  ``q_out``/
    ``k_out``/``v_out`` may be preallocated (e.g. views of one packed
    buffer, which removes the caller's concatenation).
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
    expected = (
        (num_tokens, _NUM_Q_HEADS, _HEAD_DIM),
        (num_tokens, _NUM_KV_HEADS, _HEAD_DIM),
        (num_tokens, _NUM_KV_HEADS, _HEAD_DIM),
    )
    for name, given, shape in (
        ("q_out", q_out, expected[0]),
        ("k_out", k_out, expected[1]),
        ("v_out", v_out, expected[2]),
    ):
        if given is None:
            continue
        if tuple(given.shape) != shape:
            raise ValueError(f"{name} must have shape {shape}")
        if given.dtype != mixed_qkv.dtype:
            raise TypeError(f"{name} must match mixed_qkv dtype")
        if given.device != mixed_qkv.device:
            raise ValueError(f"{name} must be on mixed_qkv device")
    if q_out is None:
        q_out = torch.empty(
            expected[0], device=mixed_qkv.device, dtype=mixed_qkv.dtype
        )
    if k_out is None:
        k_out = torch.empty(
            expected[1], device=mixed_qkv.device, dtype=mixed_qkv.dtype
        )
    if v_out is None:
        v_out = torch.empty(
            expected[2], device=mixed_qkv.device, dtype=mixed_qkv.dtype
        )

    if v_rms_weight is not None:
        kernel_v_weight = v_rms_weight.contiguous()
        use_v_weight = True
    else:
        kernel_v_weight = torch.empty(
            1, device=mixed_qkv.device, dtype=mixed_qkv.dtype
        )
        use_v_weight = False

    if num_tokens == 1 and _T1_SPLIT_ENABLED:
        block_d = triton.next_power_of_2(_HEAD_DIM)
        partials = torch.empty(
            (_T1_SPLITS, _NUM_VECTORS, block_d),
            device=mixed_qkv.device,
            dtype=torch.float32,
        )
        use_q4k = qkv_q4k is not None
        if use_q4k:
            qs_w, sc_w, mn_w, d_w, dmin_w = qkv_q4k
        else:
            qs_w = sc_w = mn_w = d_w = dmin_w = weight_q
        _fused_qkv_postprocess_split_kernel[(_NUM_VECTORS, _T1_SPLITS)](
            mixed_qkv,
            inverse_rms,
            norm_weight_q,
            norm_weight_k,
            norm_weight_v,
            weight_q,
            weight_k,
            weight_v,
            qs_w,
            sc_w,
            mn_w,
            d_w,
            dmin_w,
            partials,
            mixed_qkv.stride(1),
            weight_q.stride(0),
            weight_k.stride(0),
            weight_v.stride(0),
            qs_w.stride(0) if use_q4k else 0,
            sc_w.stride(0) if use_q4k else 0,
            mn_w.stride(0) if use_q4k else 0,
            d_w.stride(0) if use_q4k else 0,
            dmin_w.stride(0) if use_q4k else 0,
            partials.stride(0),
            partials.stride(1),
            HIDDEN_SIZE=_HIDDEN_SIZE,
            HEAD_DIM=_HEAD_DIM,
            NUM_Q_HEADS=_NUM_Q_HEADS,
            NUM_KV_HEADS=_NUM_KV_HEADS,
            BLOCK_K=_T1_BLOCK_K,
            BLOCK_D=block_d,
            SPLITS=_T1_SPLITS,
            WEIGHTS_Q4K=use_q4k,
            num_warps=_T1_WARPS,
        )
        _fused_qkv_postprocess_epilogue_kernel[(_NUM_VECTORS,)](
            partials,
            kernel_v_weight,
            q_out,
            k_out,
            v_out,
            partials.stride(0),
            partials.stride(1),
            q_out.stride(1),
            k_out.stride(1),
            v_out.stride(1),
            HEAD_DIM=_HEAD_DIM,
            NUM_Q_HEADS=_NUM_Q_HEADS,
            NUM_KV_HEADS=_NUM_KV_HEADS,
            BLOCK_D=block_d,
            SPLITS=_T1_SPLITS,
            CLIP_THRESHOLD=float(clip_threshold),
            EPSILON=float(epsilon),
            USE_V_WEIGHT=use_v_weight,
            num_warps=_T1_WARPS,
        )
        return q_out, k_out, v_out

    _fused_qkv_postprocess_kernel[
        (triton.cdiv(num_tokens, _BLOCK_TOKENS), _NUM_VECTORS)
    ](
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
        NUM_TOKENS_LOADED=num_tokens,
        HIDDEN_SIZE=_HIDDEN_SIZE,
        HEAD_DIM=_HEAD_DIM,
        NUM_Q_HEADS=_NUM_Q_HEADS,
        NUM_KV_HEADS=_NUM_KV_HEADS,
        BLOCK_T=_BLOCK_TOKENS,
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
