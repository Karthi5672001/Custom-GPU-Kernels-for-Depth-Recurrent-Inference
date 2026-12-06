

# Use only standard PyTorch operations:
#
# RMSNorm input.
# Separate or packed QKV projection.
# Reshape Q, K and V into heads.
# Clip Q and K.
# Apply V RMSNorm.

# Integrated Triton Path:
# x
# -> inverse_rms()
# -> fused_rms_qkv_projection()
# -> split_packed_qkv()
# -> clip_qk()
# -> v_rmsnorm()
# -> q, k, v

"""
Integration wrapper for the Inkling-style attention projection path.
"""

from __future__ import annotations

import torch

from fused_kernels.kernels.inverse_rms import inverse_rms
from fused_kernels.kernels.qkv_projection import (
    QKVLayout,
    fused_rms_qkv_projection,
    split_packed_qkv,
)
from fused_kernels.kernels.qk_clip import (
    INKLING_QK_CLIP_THRESHOLD,
    clip_qk,
)
from fused_kernels.kernels.v_rmsnorm import v_rmsnorm


def inkling_attention_projection(
    x: torch.Tensor,
    input_rms_weight: torch.Tensor,
    packed_qkv_weight: torch.Tensor,
    layout: QKVLayout,
    v_rms_weight: torch.Tensor | None = None,
    epsilon: float = 1e-6,
    qk_clip_threshold: float = INKLING_QK_CLIP_THRESHOLD,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run the complete unfused attention-projection preparation path.

    Parameters
    ----------
    x:
        Hidden states with shape [num_tokens, hidden_size].

    input_rms_weight:
        Input RMSNorm scale with shape [hidden_size].

    packed_qkv_weight:
        Packed projection weight with shape
        [hidden_size, q_width + k_width + v_width].

    layout:
        QKV head and dimension configuration.

    v_rms_weight:
        Optional V RMSNorm scale with shape [head_dimension].

    Returns
    -------
    q:
        [num_tokens, num_query_heads, head_dimension]

    k:
        [num_tokens, num_key_value_heads, head_dimension]

    v:
        [num_tokens, num_key_value_heads, head_dimension]
    """

    _validate_inputs(
        x=x,
        input_rms_weight=input_rms_weight,
        packed_qkv_weight=packed_qkv_weight,
        v_rms_weight=v_rms_weight,
        layout=layout,
        epsilon=epsilon,
        qk_clip_threshold=qk_clip_threshold,
    )

    inverse_rms_values = inverse_rms(
        x,
        epsilon=epsilon,
    )

    packed_qkv = fused_rms_qkv_projection(
        x,
        inverse_rms_values,
        input_rms_weight,
        packed_qkv_weight,
    )

    q, k, v = split_packed_qkv(
        packed_qkv,
        layout,
    )

    q, k = clip_qk(
        q,
        k,
        clip_threshold=qk_clip_threshold,
        epsilon=epsilon,
    )

    v = v_rmsnorm(
        v,
        weight=v_rms_weight,
        epsilon=epsilon,
    )

    return q, k, v


def _validate_inputs(
    x: torch.Tensor,
    input_rms_weight: torch.Tensor,
    packed_qkv_weight: torch.Tensor,
    v_rms_weight: torch.Tensor | None,
    layout: QKVLayout,
    epsilon: float,
    qk_clip_threshold: float,
) -> None:
    if not x.is_cuda:
        raise ValueError("x must be on a CUDA device")

    if x.ndim != 2:
        raise ValueError(
            "x must have shape [num_tokens, hidden_size]"
        )

    if x.shape[1] != layout.hidden_size:
        raise ValueError(
            f"Expected hidden size {layout.hidden_size}, "
            f"received {x.shape[1]}"
        )

    if input_rms_weight.shape != (layout.hidden_size,):
        raise ValueError(
            "input_rms_weight must have shape "
            f"[{layout.hidden_size}]"
        )

    expected_weight_shape = (
        layout.hidden_size,
        layout.packed_width,
    )

    if packed_qkv_weight.shape != expected_weight_shape:
        raise ValueError(
            "packed_qkv_weight must have shape "
            f"{expected_weight_shape}, received "
            f"{tuple(packed_qkv_weight.shape)}"
        )

    tensors = [
        input_rms_weight,
        packed_qkv_weight,
    ]

    if v_rms_weight is not None:
        if v_rms_weight.shape != (layout.head_dimension,):
            raise ValueError(
                "v_rms_weight must have shape "
                f"[{layout.head_dimension}]"
            )

        tensors.append(v_rms_weight)

    for tensor in tensors:
        if tensor.device != x.device:
            raise ValueError(
                "All tensors must be on the same CUDA device"
            )

        if tensor.dtype != x.dtype:
            raise ValueError(
                "All weights must use the same dtype as x"
            )

    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")

    if qk_clip_threshold <= 0.0:
        raise ValueError(
            "qk_clip_threshold must be positive"
        )