"""
Correctness tests for qkv_postprocess.py.

The combined Triton kernel performs:

    packed QKV
        -> per-head Q L2 clipping
        -> per-head K L2 clipping
        -> per-head V RMSNorm

The reference implementation uses only standard PyTorch operations.
"""

from __future__ import annotations

import math

import pytest
import torch

from fused_kernel.kernels.qkv_postprocess import (
    packed_qkv_postprocess,
)

from fused_kernel.kernels.qkv_projection import (
    INKLING_2_MINI_LAYOUT,
    QKVLayout,
)


TEST_LAYOUT = INKLING_2_MINI_LAYOUT

QK_CLIP_THRESHOLD = 16.0 * math.sqrt(2.0)
QK_CLIP_EPSILON = 1e-6
V_RMS_EPSILON = 1e-6


def qk_clip_reference(
    tensor: torch.Tensor,
    clip_threshold: float,
    epsilon: float,
) -> torch.Tensor:
    """
    Independent PyTorch implementation of per-head L2 clipping.
    """

    tensor_fp32 = tensor.float()

    l2_norm = torch.linalg.vector_norm(
        tensor_fp32,
        ord=2,
        dim=-1,
        keepdim=True,
    )

    safe_norm = torch.clamp(
        l2_norm,
        min=epsilon,
    )

    scale = torch.clamp(
        clip_threshold / safe_norm,
        max=1.0,
    )

    return (
        tensor_fp32 * scale
    ).to(tensor.dtype)


def v_rmsnorm_reference(
    tensor: torch.Tensor,
    weight: torch.Tensor | None,
    epsilon: float,
) -> torch.Tensor:
    """
    Independent PyTorch implementation of per-head V RMSNorm.
    """

    tensor_fp32 = tensor.float()

    inverse_rms = torch.rsqrt(
        torch.mean(
            tensor_fp32 * tensor_fp32,
            dim=-1,
            keepdim=True,
        )
        + epsilon
    )

    output = tensor_fp32 * inverse_rms

    if weight is not None:
        output = (
            output
            * weight.float().reshape(
                1,
                1,
                -1,
            )
        )

    return output.to(tensor.dtype)


def packed_qkv_postprocess_reference(
    packed_qkv: torch.Tensor,
    layout: QKVLayout,
    v_rms_weight: torch.Tensor | None,
    qk_clip_threshold: float,
    qk_clip_epsilon: float,
    v_rms_epsilon: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    Independent reference for the complete packed-QKV post-processing
    operation.
    """

    num_tokens = packed_qkv.shape[0]

    q = packed_qkv[
        :,
        layout.q_slice,
    ].reshape(
        num_tokens,
        layout.num_query_heads,
        layout.head_dimension,
    )

    k = packed_qkv[
        :,
        layout.k_slice,
    ].reshape(
        num_tokens,
        layout.num_key_value_heads,
        layout.head_dimension,
    )

    v = packed_qkv[
        :,
        layout.v_slice,
    ].reshape(
        num_tokens,
        layout.num_key_value_heads,
        layout.head_dimension,
    )

    q_output = qk_clip_reference(
        q,
        clip_threshold=qk_clip_threshold,
        epsilon=qk_clip_epsilon,
    )

    k_output = qk_clip_reference(
        k,
        clip_threshold=qk_clip_threshold,
        epsilon=qk_clip_epsilon,
    )

    v_output = v_rmsnorm_reference(
        v,
        weight=v_rms_weight,
        epsilon=v_rms_epsilon,
    )

    return q_output, k_output, v_output


def create_test_inputs(
    num_tokens: int,
    dtype: torch.dtype,
    layout: QKVLayout,
    use_v_weight: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
]:
    """
    Create deterministic packed QKV input.

    The scale is deliberately large enough to ensure that some Q and K
    head vectors exceed the clipping threshold.
    """

    torch.manual_seed(0)

    packed_qkv = (
        torch.randn(
            (
                num_tokens,
                layout.packed_width,
            ),
            device="cuda",
            dtype=dtype,
        )
        * 4.0
    ).contiguous()

    if use_v_weight:
        v_rms_weight = (
            1.0
            + 0.05
            * torch.randn(
                layout.head_dimension,
                device="cuda",
                dtype=dtype,
            )
        ).contiguous()
    else:
        v_rms_weight = None

    return packed_qkv, v_rms_weight


def tolerances(
    dtype: torch.dtype,
) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-5, 1e-5

    if dtype == torch.float16:
        return 3e-3, 3e-3

    if dtype == torch.bfloat16:
        return 2e-2, 2e-2

    raise ValueError(
        f"Unsupported dtype: {dtype}"
    )


@pytest.mark.parametrize(
    "num_tokens",
    [
        1,
        3,
        17,
        128,
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
    ],
)
@pytest.mark.parametrize(
    "use_v_weight",
    [
        False,
        True,
    ],
)
def test_packed_qkv_postprocess_matches_reference(
    num_tokens: int,
    dtype: torch.dtype,
    use_v_weight: bool,
):
    """
    Compare all three Triton outputs with the independent reference.
    """

    layout = TEST_LAYOUT

    packed_qkv, v_rms_weight = create_test_inputs(
        num_tokens=num_tokens,
        dtype=dtype,
        layout=layout,
        use_v_weight=use_v_weight,
    )

    expected_q, expected_k, expected_v = (
        packed_qkv_postprocess_reference(
            packed_qkv=packed_qkv,
            layout=layout,
            v_rms_weight=v_rms_weight,
            qk_clip_threshold=QK_CLIP_THRESHOLD,
            qk_clip_epsilon=QK_CLIP_EPSILON,
            v_rms_epsilon=V_RMS_EPSILON,
        )
    )

    actual_q, actual_k, actual_v = (
        packed_qkv_postprocess(
            packed_qkv=packed_qkv,
            layout=layout,
            v_rms_weight=v_rms_weight,
            qk_clip_threshold=QK_CLIP_THRESHOLD,
            qk_clip_epsilon=QK_CLIP_EPSILON,
            v_rms_epsilon=V_RMS_EPSILON,
        )
    )

    assert actual_q.shape == (
        num_tokens,
        layout.num_query_heads,
        layout.head_dimension,
    )

    assert actual_k.shape == (
        num_tokens,
        layout.num_key_value_heads,
        layout.head_dimension,
    )

    assert actual_v.shape == (
        num_tokens,
        layout.num_key_value_heads,
        layout.head_dimension,
    )

    assert actual_q.dtype == dtype
    assert actual_k.dtype == dtype
    assert actual_v.dtype == dtype

    assert torch.isfinite(actual_q).all()
    assert torch.isfinite(actual_k).all()
    assert torch.isfinite(actual_v).all()

    rtol, atol = tolerances(dtype)

    torch.testing.assert_close(
        actual_q,
        expected_q,
        rtol=rtol,
        atol=atol,
    )

    torch.testing.assert_close(
        actual_k,
        expected_k,
        rtol=rtol,
        atol=atol,
    )

    torch.testing.assert_close(
        actual_v,
        expected_v,
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
    ],
)
def test_qk_output_norms_respect_threshold(
    dtype: torch.dtype,
):
    """
    Confirm that every final Q and K head is within the clip limit.
    """

    layout = TEST_LAYOUT

    packed_qkv, _ = create_test_inputs(
        num_tokens=17,
        dtype=dtype,
        layout=layout,
        use_v_weight=False,
    )

    q_output, k_output, _ = packed_qkv_postprocess(
        packed_qkv=packed_qkv,
        layout=layout,
        v_rms_weight=None,
        qk_clip_threshold=QK_CLIP_THRESHOLD,
        qk_clip_epsilon=QK_CLIP_EPSILON,
        v_rms_epsilon=V_RMS_EPSILON,
    )

    q_norms = torch.linalg.vector_norm(
        q_output.float(),
        ord=2,
        dim=-1,
    )

    k_norms = torch.linalg.vector_norm(
        k_output.float(),
        ord=2,
        dim=-1,
    )

    tolerance = (
        5e-2
        if dtype == torch.bfloat16
        else 1e-2
    )

    assert (
        q_norms
        <= QK_CLIP_THRESHOLD + tolerance
    ).all()

    assert (
        k_norms
        <= QK_CLIP_THRESHOLD + tolerance
    ).all()


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
    ],
)
def test_weight_free_v_output_has_unit_rms(
    dtype: torch.dtype,
):
    """
    Confirm that weight-free V RMSNorm produces approximately unit RMS.
    """

    layout = TEST_LAYOUT

    packed_qkv, _ = create_test_inputs(
        num_tokens=17,
        dtype=dtype,
        layout=layout,
        use_v_weight=False,
    )

    _, _, v_output = packed_qkv_postprocess(
        packed_qkv=packed_qkv,
        layout=layout,
        v_rms_weight=None,
        qk_clip_threshold=QK_CLIP_THRESHOLD,
        qk_clip_epsilon=QK_CLIP_EPSILON,
        v_rms_epsilon=V_RMS_EPSILON,
    )

    output_rms = torch.sqrt(
        torch.mean(
            v_output.float() * v_output.float(),
            dim=-1,
        )
    )

    tolerance = (
        2e-2
        if dtype == torch.bfloat16
        else 5e-3
    )

    torch.testing.assert_close(
        output_rms,
        torch.ones_like(output_rms),
        rtol=tolerance,
        atol=tolerance,
    )


def test_packed_region_boundaries():
    """
    Confirm that Q, K and V read from the correct packed regions.

    Q values are below the clip threshold and should remain 1.
    K values are below the clip threshold and should remain 2.
    V values are constant 3 and should become approximately 1 after
    weight-free RMSNorm.
    """

    layout = TEST_LAYOUT
    num_tokens = 2

    packed_qkv = torch.empty(
        (
            num_tokens,
            layout.packed_width,
        ),
        device="cuda",
        dtype=torch.float32,
    )

    packed_qkv[:, layout.q_slice] = 1.0
    packed_qkv[:, layout.k_slice] = 2.0
    packed_qkv[:, layout.v_slice] = 3.0

    q_output, k_output, v_output = (
        packed_qkv_postprocess(
            packed_qkv=packed_qkv,
            layout=layout,
            v_rms_weight=None,
            qk_clip_threshold=QK_CLIP_THRESHOLD,
            qk_clip_epsilon=QK_CLIP_EPSILON,
            v_rms_epsilon=V_RMS_EPSILON,
        )
    )

    torch.testing.assert_close(
        q_output,
        torch.ones_like(q_output),
        rtol=1e-5,
        atol=1e-5,
    )

    torch.testing.assert_close(
        k_output,
        torch.full_like(
            k_output,
            2.0,
        ),
        rtol=1e-5,
        atol=1e-5,
    )

    torch.testing.assert_close(
        v_output,
        torch.ones_like(v_output),
        rtol=1e-5,
        atol=1e-5,
    )


def test_zero_input_remains_finite():
    layout = TEST_LAYOUT

    packed_qkv = torch.zeros(
        (
            4,
            layout.packed_width,
        ),
        device="cuda",
        dtype=torch.float32,
    )

    q_output, k_output, v_output = (
        packed_qkv_postprocess(
            packed_qkv=packed_qkv,
            layout=layout,
            v_rms_weight=None,
            qk_clip_threshold=QK_CLIP_THRESHOLD,
            qk_clip_epsilon=QK_CLIP_EPSILON,
            v_rms_epsilon=V_RMS_EPSILON,
        )
    )

    assert torch.count_nonzero(q_output) == 0
    assert torch.count_nonzero(k_output) == 0
    assert torch.count_nonzero(v_output) == 0

    assert torch.isfinite(q_output).all()
    assert torch.isfinite(k_output).all()
    assert torch.isfinite(v_output).all()


def test_rejects_wrong_packed_width():
    layout = TEST_LAYOUT

    packed_qkv = torch.randn(
        (
            4,
            layout.packed_width - 1,
        ),
        device="cuda",
        dtype=torch.bfloat16,
    )

    with pytest.raises(
        ValueError,
        match="packed width",
    ):
        packed_qkv_postprocess(
            packed_qkv=packed_qkv,
            layout=layout,
            v_rms_weight=None,
            qk_clip_threshold=QK_CLIP_THRESHOLD,
        )


def test_rejects_wrong_v_weight_shape():
    layout = TEST_LAYOUT

    packed_qkv = torch.randn(
        (
            4,
            layout.packed_width,
        ),
        device="cuda",
        dtype=torch.bfloat16,
    )

    wrong_weight = torch.ones(
        layout.head_dimension - 1,
        device="cuda",
        dtype=torch.bfloat16,
    )

    with pytest.raises(
        ValueError,
        match="v_rms_weight",
    ):
        packed_qkv_postprocess(
            packed_qkv=packed_qkv,
            layout=layout,
            v_rms_weight=wrong_weight,
            qk_clip_threshold=QK_CLIP_THRESHOLD,
        )