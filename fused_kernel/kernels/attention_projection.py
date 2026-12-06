"""
attention_projection.py

Integration wrapper for the Inkling-style attention projection path.

Pipeline:

    hidden states
        -> inverse RMS
        -> RMS-scaled packed QKV projection
        -> split packed Q, K and V
        -> Q/K L2 clipping
        -> V RMSNorm
        -> final Q, K and V

This is intentionally an unfused integration baseline. The individual
Triton kernels remain separate so their correctness and performance can
be measured before deeper fusion is attempted.

python -c "from fused_kernel.kernels.attention_projection import inkling_attention_projection; print('Import passed')"
python -m pytest .\\fused_kernel\\kernels\\tests\\test_attention_projection.py -x -v
python -m pytest .\\fused_kernel\\kernels\\tests -v
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from fused_kernel.kernels.inverse_rms import inverse_rms

from fused_kernel.kernels.qkv_projection import (
    INKLING_2_MINI_LAYOUT,
    QKVLayout,
    fused_rms_qkv_projection,
    split_packed_qkv,
)

from fused_kernel.kernels.qk_clip import (
    INKLING_QK_CLIP_THRESHOLD,
    clip_qk,
)

from fused_kernel.kernels.v_rmsnorm import v_rmsnorm

from fused_kernel.kernels.qkv_postprocess import (
    packed_qkv_postprocess,
)


@dataclass
class AttentionProjectionIntermediates:
    """
    Intermediate tensors produced by the integrated kernel pipeline.

    These values are returned only when return_intermediates=True.
    They support stage-by-stage comparison against the independent
    PyTorch reference implementation.
    """

    inverse_rms: torch.Tensor
    packed_qkv: torch.Tensor

    q_before_clip: torch.Tensor
    k_before_clip: torch.Tensor
    v_before_norm: torch.Tensor

    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor


def inkling_attention_projection(
    hidden_states: torch.Tensor,
    input_rms_weight: torch.Tensor,
    packed_qkv_weight: torch.Tensor,
    v_rms_weight: torch.Tensor | None = None,
    *,
    layout: QKVLayout = INKLING_2_MINI_LAYOUT,
    input_rms_epsilon: float = 1e-6,
    qk_clip_threshold: float = INKLING_QK_CLIP_THRESHOLD,
    qk_clip_epsilon: float = 1e-6,
    v_rms_epsilon: float = 1e-6,
    return_intermediates: bool = False,
    use_packed_postprocess: bool = True,
) -> (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    | AttentionProjectionIntermediates
):
    """
    Run the complete attention-projection preparation pathway.

    Parameters
    ----------
    hidden_states:
        Input hidden states with shape:

            [num_tokens, hidden_size]

    input_rms_weight:
        Learned input RMSNorm scale with shape:

            [hidden_size]

    packed_qkv_weight:
        Packed QKV projection weight with shape:

            [hidden_size, packed_width]

        The expected packed order is:

            [W_Q^T | W_K^T | W_V^T]

    v_rms_weight:
        Optional learned V RMSNorm scale with shape:

            [head_dimension]

        Pass None when V normalisation is weight-free.

    layout:
        QKV dimensions and packed-output layout.

    input_rms_epsilon:
        Epsilon used when calculating the input inverse RMS.

    qk_clip_threshold:
        Maximum permitted per-head L2 norm for Q and K.

    qk_clip_epsilon:
        Epsilon used in the Q/K clipping denominator.

    v_rms_epsilon:
        Epsilon used by V RMSNorm.

    return_intermediates:
        If False, return:

            q, k, v

        If True, return AttentionProjectionIntermediates.

    Returns
    -------
    q:
        Shape:

            [num_tokens, num_query_heads, head_dimension]

    k:
        Shape:

            [num_tokens, num_key_value_heads, head_dimension]

    v:
        Shape:

            [num_tokens, num_key_value_heads, head_dimension]
    """

    _validate_attention_projection_inputs(
        hidden_states=hidden_states,
        input_rms_weight=input_rms_weight,
        packed_qkv_weight=packed_qkv_weight,
        v_rms_weight=v_rms_weight,
        layout=layout,
        input_rms_epsilon=input_rms_epsilon,
        qk_clip_threshold=qk_clip_threshold,
        qk_clip_epsilon=qk_clip_epsilon,
        v_rms_epsilon=v_rms_epsilon,
    )

    # Stage 1:
    # Calculate one FP32 inverse-RMS value per token.
    inverse_rms_values = inverse_rms(
        hidden_states,
        epsilon=input_rms_epsilon,
    )

    # Stage 2:
    # Apply input RMS scaling inside the packed QKV GEMM prologue.
    #
    # The complete normalised hidden-state tensor is not materialised.
    packed_qkv = fused_rms_qkv_projection(
        hidden_states,
        inverse_rms_values,
        input_rms_weight,
        packed_qkv_weight,
    )
    q_before_clip, k_before_clip, v_before_norm = split_packed_qkv(
        packed_qkv,
        layout,
    )

    if use_packed_postprocess:
        q, k, v = packed_qkv_postprocess(
            packed_qkv=packed_qkv,
            layout=layout,
            v_rms_weight=v_rms_weight,
            qk_clip_threshold=qk_clip_threshold,
            qk_clip_epsilon=qk_clip_epsilon,
            v_rms_epsilon=v_rms_epsilon,
        )
    else:
        q, k = clip_qk(
            q_before_clip,
            k_before_clip,
            clip_threshold=qk_clip_threshold,
            epsilon=qk_clip_epsilon,
        )

        v = v_rmsnorm(
            v_before_norm,
            weight=v_rms_weight,
            epsilon=v_rms_epsilon,
        )

    if return_intermediates:
        return AttentionProjectionIntermediates(
            inverse_rms=inverse_rms_values,
            packed_qkv=packed_qkv,
            q_before_clip=q_before_clip,
            k_before_clip=k_before_clip,
            v_before_norm=v_before_norm,
            q=q,
            k=k,
            v=v,
        )

    return q, k, v


def _validate_attention_projection_inputs(
    hidden_states: torch.Tensor,
    input_rms_weight: torch.Tensor,
    packed_qkv_weight: torch.Tensor,
    v_rms_weight: torch.Tensor | None,
    layout: QKVLayout,
    input_rms_epsilon: float,
    qk_clip_threshold: float,
    qk_clip_epsilon: float,
    v_rms_epsilon: float,
) -> None:
    """
    Validate the shared tensor contract before launching any kernels.
    """

    if not isinstance(layout, QKVLayout):
        raise TypeError(
            "layout must be an instance of QKVLayout"
        )

    if not hidden_states.is_cuda:
        raise ValueError(
            "hidden_states must be on a CUDA device"
        )

    if hidden_states.ndim != 2:
        raise ValueError(
            "hidden_states must have shape "
            "[num_tokens, hidden_size]"
        )

    if hidden_states.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise TypeError(
            "hidden_states must use FP16, BF16 or FP32"
        )

    num_tokens, hidden_size = hidden_states.shape

    if num_tokens <= 0:
        raise ValueError(
            "hidden_states must contain at least one token"
        )

    if hidden_size != layout.hidden_size:
        raise ValueError(
            f"Expected hidden size {layout.hidden_size}, "
            f"received {hidden_size}"
        )

    if hidden_states.stride(1) != 1:
        raise ValueError(
            "The hidden dimension of hidden_states "
            "must be contiguous"
        )

    if not input_rms_weight.is_cuda:
        raise ValueError(
            "input_rms_weight must be on a CUDA device"
        )

    if input_rms_weight.shape != (layout.hidden_size,):
        raise ValueError(
            "input_rms_weight must have shape "
            f"[{layout.hidden_size}], received "
            f"{tuple(input_rms_weight.shape)}"
        )

    expected_qkv_weight_shape = (
        layout.hidden_size,
        layout.packed_width,
    )

    if not packed_qkv_weight.is_cuda:
        raise ValueError(
            "packed_qkv_weight must be on a CUDA device"
        )

    if packed_qkv_weight.shape != expected_qkv_weight_shape:
        raise ValueError(
            "packed_qkv_weight must have shape "
            f"{expected_qkv_weight_shape}, received "
            f"{tuple(packed_qkv_weight.shape)}"
        )

    if packed_qkv_weight.stride(1) != 1:
        raise ValueError(
            "packed_qkv_weight must be contiguous along "
            "the packed output dimension"
        )

    tensors_to_check = [
        ("input_rms_weight", input_rms_weight),
        ("packed_qkv_weight", packed_qkv_weight),
    ]

    if v_rms_weight is not None:
        if not v_rms_weight.is_cuda:
            raise ValueError(
                "v_rms_weight must be on a CUDA device"
            )

        if v_rms_weight.shape != (layout.head_dimension,):
            raise ValueError(
                "v_rms_weight must have shape "
                f"[{layout.head_dimension}], received "
                f"{tuple(v_rms_weight.shape)}"
            )

        tensors_to_check.append(
            ("v_rms_weight", v_rms_weight)
        )

    for tensor_name, tensor in tensors_to_check:
        if tensor.device != hidden_states.device:
            raise ValueError(
                f"{tensor_name} and hidden_states must be "
                "on the same CUDA device"
            )

        if tensor.dtype != hidden_states.dtype:
            raise ValueError(
                f"{tensor_name} must use the same dtype as "
                "hidden_states"
            )

    if input_rms_epsilon <= 0.0:
        raise ValueError(
            "input_rms_epsilon must be greater than zero"
        )

    if qk_clip_threshold <= 0.0:
        raise ValueError(
            "qk_clip_threshold must be greater than zero"
        )

    if qk_clip_epsilon <= 0.0:
        raise ValueError(
            "qk_clip_epsilon must be greater than zero"
        )

    if v_rms_epsilon <= 0.0:
        raise ValueError(
            "v_rms_epsilon must be greater than zero"
        )