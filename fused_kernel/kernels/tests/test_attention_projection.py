"""
Integration tests for attention_projection.py.

The integrated Triton pathway is compared against an independent
PyTorch reference implementation.

Pipeline tested:

    hidden states
        -> inverse RMS
        -> RMS-scaled packed QKV projection
        -> split Q, K and V
        -> Q/K L2 clipping
        -> V RMSNorm
"""
from __future__ import annotations

import math

import pytest
import torch

from fused_kernel.kernels.attention_projection import (
    AttentionProjectionIntermediates,
    inkling_attention_projection,
)

from fused_kernel.kernels.qkv_projection import (
    INKLING_2_MINI_LAYOUT,
    QKVLayout,
)

r"""
Run with:

python -m pytest .\inkling_kernel\kernels\tests\test_attention_projection.py -x -v
"""

TEST_LAYOUT = INKLING_2_MINI_LAYOUT

QK_CLIP_THRESHOLD = 16.0 * math.sqrt(2.0)

INPUT_RMS_EPSILON = 1e-6
QK_CLIP_EPSILON = 1e-6
V_RMS_EPSILON = 1e-6


def attention_projection_reference(
    hidden_states: torch.Tensor,
    input_rms_weight: torch.Tensor,
    packed_qkv_weight: torch.Tensor,
    layout: QKVLayout,
    v_rms_weight: torch.Tensor | None,
    input_rms_epsilon: float,
    qk_clip_threshold: float,
    qk_clip_epsilon: float,
    v_rms_epsilon: float,
) -> dict[str, torch.Tensor]:
    """
    Independent PyTorch reference implementation.

    None of the custom Triton kernels are called here.
    """

    hidden_states_fp32 = hidden_states.float()
    input_rms_weight_fp32 = input_rms_weight.float()
    packed_qkv_weight_fp32 = packed_qkv_weight.float()

    # Stage 1: one inverse-RMS value per token.
    inverse_rms = torch.rsqrt(
        torch.mean(
            hidden_states_fp32 * hidden_states_fp32,
            dim=-1,
        )
        + input_rms_epsilon
    )

    # Reconstruct the mathematically normalised input.
    normalised_hidden_states = (
        hidden_states_fp32
        * input_rms_weight_fp32.unsqueeze(0)
        * inverse_rms.unsqueeze(1)
    )

    # Stage 2: packed QKV projection.
    packed_qkv_fp32 = (
        normalised_hidden_states
        @ packed_qkv_weight_fp32
    )

    packed_qkv = packed_qkv_fp32.to(
        hidden_states.dtype
    )

    num_tokens = hidden_states.shape[0]

    # Stage 3: split packed Q, K and V.
    q_before_clip = packed_qkv[
        :,
        layout.q_slice,
    ].reshape(
        num_tokens,
        layout.num_query_heads,
        layout.head_dimension,
    )

    k_before_clip = packed_qkv[
        :,
        layout.k_slice,
    ].reshape(
        num_tokens,
        layout.num_key_value_heads,
        layout.head_dimension,
    )

    v_before_norm = packed_qkv[
        :,
        layout.v_slice,
    ].reshape(
        num_tokens,
        layout.num_key_value_heads,
        layout.head_dimension,
    )

    # Stage 4: independent Q/K clipping.
    q = l2_clip_reference(
        q_before_clip,
        clip_threshold=qk_clip_threshold,
        epsilon=qk_clip_epsilon,
    )

    k = l2_clip_reference(
        k_before_clip,
        clip_threshold=qk_clip_threshold,
        epsilon=qk_clip_epsilon,
    )

    # Stage 5: independent per-head V RMSNorm.
    v = v_rmsnorm_reference(
        v_before_norm,
        weight=v_rms_weight,
        epsilon=v_rms_epsilon,
    )

    return {
        "inverse_rms": inverse_rms,
        "normalised_hidden_states": normalised_hidden_states,
        "packed_qkv": packed_qkv,
        "q_before_clip": q_before_clip,
        "k_before_clip": k_before_clip,
        "v_before_norm": v_before_norm,
        "q": q,
        "k": k,
        "v": v,
    }


def l2_clip_reference(
    tensor: torch.Tensor,
    clip_threshold: float,
    epsilon: float,
) -> torch.Tensor:
    """
    Independent per-head L2 clipping reference.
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
    value: torch.Tensor,
    weight: torch.Tensor | None,
    epsilon: float,
) -> torch.Tensor:
    """
    Independent per-head V RMSNorm reference.
    """

    value_fp32 = value.float()

    inverse_rms = torch.rsqrt(
        torch.mean(
            value_fp32 * value_fp32,
            dim=-1,
            keepdim=True,
        )
        + epsilon
    )

    output = value_fp32 * inverse_rms

    if weight is not None:
        output = (
            output
            * weight.float().reshape(1, 1, -1)
        )

    return output.to(value.dtype)


def create_test_inputs(
    num_tokens: int,
    dtype: torch.dtype,
    layout: QKVLayout,
    use_v_weight: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """
    Create deterministic inputs for an integration test.

    The projection weights use a moderate scale to avoid unnecessarily
    large FP16/BF16 outputs while still causing some Q/K vectors to
    cross the clipping threshold.
    """

    torch.manual_seed(0)

    device = torch.device("cuda")

    hidden_states = torch.randn(
        (
            num_tokens,
            layout.hidden_size,
        ),
        device=device,
        dtype=dtype,
    )

    # Keep RMSNorm scales close to one.
    input_rms_weight = (
        1.0
        + 0.05
        * torch.randn(
            layout.hidden_size,
            device=device,
            dtype=dtype,
        )
    )

    packed_qkv_weight = (
        0.02
        * torch.randn(
            (
                layout.hidden_size,
                layout.packed_width,
            ),
            device=device,
            dtype=dtype,
        )
    ).contiguous()

    if use_v_weight:
        v_rms_weight = (
            1.0
            + 0.05
            * torch.randn(
                layout.head_dimension,
                device=device,
                dtype=dtype,
            )
        )
    else:
        v_rms_weight = None

    return (
        hidden_states,
        input_rms_weight,
        packed_qkv_weight,
        v_rms_weight,
    )


def tolerances(
    dtype: torch.dtype,
) -> tuple[float, float]:
    """
    Integration tolerances.

    The projection uses lower-precision Tensor Core operands with FP32
    accumulation, while the reference computes the projection in FP32.
    """

    if dtype == torch.float16:
        return 2e-2, 2e-2

    if dtype == torch.bfloat16:
        return 3e-2, 3e-2

    if dtype == torch.float32:
        return 1e-4, 1e-4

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
@pytest.mark.parametrize(
    "use_packed_postprocess",
    [
        False,
        True,
    ],
)
def test_attention_projection_matches_reference(
    num_tokens: int,
    dtype: torch.dtype,
    use_v_weight: bool,
    use_packed_postprocess: bool,
):
    """
    Compare every available integrated intermediate and final output.
    """

    layout = TEST_LAYOUT

    (
        hidden_states,
        input_rms_weight,
        packed_qkv_weight,
        v_rms_weight,
    ) = create_test_inputs(
        num_tokens=num_tokens,
        dtype=dtype,
        layout=layout,
        use_v_weight=use_v_weight,
    )

    expected = attention_projection_reference(
        hidden_states=hidden_states,
        input_rms_weight=input_rms_weight,
        packed_qkv_weight=packed_qkv_weight,
        layout=layout,
        v_rms_weight=v_rms_weight,
        input_rms_epsilon=INPUT_RMS_EPSILON,
        qk_clip_threshold=QK_CLIP_THRESHOLD,
        qk_clip_epsilon=QK_CLIP_EPSILON,
        v_rms_epsilon=V_RMS_EPSILON,
    )

    actual = inkling_attention_projection(
        hidden_states=hidden_states,
        input_rms_weight=input_rms_weight,
        packed_qkv_weight=packed_qkv_weight,
        v_rms_weight=v_rms_weight,
        layout=layout,
        input_rms_epsilon=INPUT_RMS_EPSILON,
        qk_clip_threshold=QK_CLIP_THRESHOLD,
        qk_clip_epsilon=QK_CLIP_EPSILON,
        v_rms_epsilon=V_RMS_EPSILON,
        use_packed_postprocess=use_packed_postprocess,
        return_intermediates=True,
    )

    assert isinstance(
        actual,
        AttentionProjectionIntermediates,
    )

    assert actual.inverse_rms.shape == (
        num_tokens,
    )

    assert actual.packed_qkv.shape == (
        num_tokens,
        layout.packed_width,
    )

    assert actual.q.shape == (
        num_tokens,
        layout.num_query_heads,
        layout.head_dimension,
    )

    assert actual.k.shape == (
        num_tokens,
        layout.num_key_value_heads,
        layout.head_dimension,
    )

    assert actual.v.shape == (
        num_tokens,
        layout.num_key_value_heads,
        layout.head_dimension,
    )

    assert actual.q.dtype == dtype
    assert actual.k.dtype == dtype
    assert actual.v.dtype == dtype

    for tensor in (
        actual.inverse_rms,
        actual.packed_qkv,
        actual.q_before_clip,
        actual.k_before_clip,
        actual.v_before_norm,
        actual.q,
        actual.k,
        actual.v,
    ):
        assert torch.isfinite(tensor).all()

    rtol, atol = tolerances(dtype)

    torch.testing.assert_close(
        actual.inverse_rms,
        expected["inverse_rms"],
        rtol=1e-5,
        atol=1e-6,
    )

    torch.testing.assert_close(
        actual.packed_qkv.float(),
        expected["packed_qkv"].float(),
        rtol=rtol,
        atol=atol,
    )

    torch.testing.assert_close(
        actual.q_before_clip.float(),
        expected["q_before_clip"].float(),
        rtol=rtol,
        atol=atol,
    )

    torch.testing.assert_close(
        actual.k_before_clip.float(),
        expected["k_before_clip"].float(),
        rtol=rtol,
        atol=atol,
    )

    torch.testing.assert_close(
        actual.v_before_norm.float(),
        expected["v_before_norm"].float(),
        rtol=rtol,
        atol=atol,
    )

    torch.testing.assert_close(
        actual.q.float(),
        expected["q"].float(),
        rtol=rtol,
        atol=atol,
    )

    torch.testing.assert_close(
        actual.k.float(),
        expected["k"].float(),
        rtol=rtol,
        atol=atol,
    )

    torch.testing.assert_close(
        actual.v.float(),
        expected["v"].float(),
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
@pytest.mark.parametrize(
    "use_packed_postprocess",
    [
        False,
        True,
    ],
)
def test_attention_projection_default_return(
    dtype: torch.dtype,
    use_packed_postprocess: bool,
):
    """
    Confirm that return_intermediates=False returns the Q/K/V tuple.
    """

    layout = TEST_LAYOUT

    (
        hidden_states,
        input_rms_weight,
        packed_qkv_weight,
        v_rms_weight,
    ) = create_test_inputs(
        num_tokens=4,
        dtype=dtype,
        layout=layout,
        use_v_weight=True,
    )

    result = inkling_attention_projection(
        hidden_states=hidden_states,
        input_rms_weight=input_rms_weight,
        packed_qkv_weight=packed_qkv_weight,
        v_rms_weight=v_rms_weight,
        layout=layout,
        qk_clip_threshold=QK_CLIP_THRESHOLD,
        return_intermediates=False,
    )

    assert isinstance(result, tuple)
    assert len(result) == 3

    q, k, v = result

    assert q.shape == (
        4,
        layout.num_query_heads,
        layout.head_dimension,
    )

    assert k.shape == (
        4,
        layout.num_key_value_heads,
        layout.head_dimension,
    )

    assert v.shape == (
        4,
        layout.num_key_value_heads,
        layout.head_dimension,
    )


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
    ],
)
@pytest.mark.parametrize(
    "use_packed_postprocess",
    [
        False,
        True,
    ],
)
def test_attention_projection_qk_norm_limit(
    dtype: torch.dtype,
    use_packed_postprocess: bool,
):
    """
    Confirm that every final Q/K head respects the clip threshold.
    """

    layout = TEST_LAYOUT

    (
        hidden_states,
        input_rms_weight,
        packed_qkv_weight,
        v_rms_weight,
    ) = create_test_inputs(
        num_tokens=17,
        dtype=dtype,
        layout=layout,
        use_v_weight=False,
    )

    q, k, _ = inkling_attention_projection(
        hidden_states=hidden_states,
        input_rms_weight=input_rms_weight,
        packed_qkv_weight=packed_qkv_weight,
        v_rms_weight=v_rms_weight,
        layout=layout,
        qk_clip_threshold=QK_CLIP_THRESHOLD,
    )

    q_norms = torch.linalg.vector_norm(
        q.float(),
        ord=2,
        dim=-1,
    )

    k_norms = torch.linalg.vector_norm(
        k.float(),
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
@pytest.mark.parametrize(
    "use_packed_postprocess",
    [
        False,
        True,
    ],
)
def test_attention_projection_weight_free_v_rms(
    dtype: torch.dtype,
    use_packed_postprocess: bool,
):
    """
    Confirm that weight-free V RMSNorm produces approximately unit RMS.
    """

    layout = TEST_LAYOUT

    (
        hidden_states,
        input_rms_weight,
        packed_qkv_weight,
        _,
    ) = create_test_inputs(
        num_tokens=17,
        dtype=dtype,
        layout=layout,
        use_v_weight=False,
    )

    _, _, v = inkling_attention_projection(
        hidden_states=hidden_states,
        input_rms_weight=input_rms_weight,
        packed_qkv_weight=packed_qkv_weight,
        v_rms_weight=None,
        layout=layout,
    )

    v_rms = torch.sqrt(
        torch.mean(
            v.float() * v.float(),
            dim=-1,
        )
    )

    tolerance = (
        2e-2
        if dtype == torch.bfloat16
        else 5e-3
    )

    torch.testing.assert_close(
        v_rms,
        torch.ones_like(v_rms),
        rtol=tolerance,
        atol=tolerance,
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
def test_packed_and_separate_postprocess_paths_match(
    num_tokens: int,
    dtype: torch.dtype,
    use_v_weight: bool,
):
    layout = TEST_LAYOUT

    (
        hidden_states,
        input_rms_weight,
        packed_qkv_weight,
        v_rms_weight,
    ) = create_test_inputs(
        num_tokens=num_tokens,
        dtype=dtype,
        layout=layout,
        use_v_weight=use_v_weight,
    )

    separate_q, separate_k, separate_v = (
        inkling_attention_projection(
            hidden_states=hidden_states,
            input_rms_weight=input_rms_weight,
            packed_qkv_weight=packed_qkv_weight,
            v_rms_weight=v_rms_weight,
            layout=layout,
            input_rms_epsilon=INPUT_RMS_EPSILON,
            qk_clip_threshold=QK_CLIP_THRESHOLD,
            qk_clip_epsilon=QK_CLIP_EPSILON,
            v_rms_epsilon=V_RMS_EPSILON,
            use_packed_postprocess=False,
            return_intermediates=False,
        )
    )

    packed_q, packed_k, packed_v = (
        inkling_attention_projection(
            hidden_states=hidden_states,
            input_rms_weight=input_rms_weight,
            packed_qkv_weight=packed_qkv_weight,
            v_rms_weight=v_rms_weight,
            layout=layout,
            input_rms_epsilon=INPUT_RMS_EPSILON,
            qk_clip_threshold=QK_CLIP_THRESHOLD,
            qk_clip_epsilon=QK_CLIP_EPSILON,
            v_rms_epsilon=V_RMS_EPSILON,
            use_packed_postprocess=True,
            return_intermediates=False,
        )
    )

    rtol, atol = tolerances(dtype)

    torch.testing.assert_close(
        packed_q,
        separate_q,
        rtol=rtol,
        atol=atol,
    )

    torch.testing.assert_close(
        packed_k,
        separate_k,
        rtol=rtol,
        atol=atol,
    )

    torch.testing.assert_close(
        packed_v,
        separate_v,
        rtol=rtol,
        atol=atol,
    )

    for tensor in (
        packed_q,
        packed_k,
        packed_v,
    ):
        assert torch.isfinite(tensor).all()

@pytest.mark.parametrize(
    "use_packed_postprocess",
    [
        False,
        True,
    ],
)
def test_attention_projection_intermediates_available(
    use_packed_postprocess: bool,
):
    layout = TEST_LAYOUT

    (
        hidden_states,
        input_rms_weight,
        packed_qkv_weight,
        v_rms_weight,
    ) = create_test_inputs(
        num_tokens=4,
        dtype=torch.bfloat16,
        layout=layout,
        use_v_weight=True,
    )

    result = inkling_attention_projection(
        hidden_states=hidden_states,
        input_rms_weight=input_rms_weight,
        packed_qkv_weight=packed_qkv_weight,
        v_rms_weight=v_rms_weight,
        layout=layout,
        use_packed_postprocess=use_packed_postprocess,
        return_intermediates=True,
    )

    assert isinstance(
        result,
        AttentionProjectionIntermediates,
    )

    assert result.q_before_clip.shape == (
        4,
        layout.num_query_heads,
        layout.head_dimension,
    )

    assert result.k_before_clip.shape == (
        4,
        layout.num_key_value_heads,
        layout.head_dimension,
    )

    assert result.v_before_norm.shape == (
        4,
        layout.num_key_value_heads,
        layout.head_dimension,
    )

def test_attention_projection_rejects_wrong_hidden_size():
    layout = TEST_LAYOUT

    hidden_states = torch.randn(
        (4, layout.hidden_size - 1),
        device="cuda",
        dtype=torch.bfloat16,
    )

    input_rms_weight = torch.ones(
        layout.hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
    )

    packed_qkv_weight = torch.randn(
        (
            layout.hidden_size,
            layout.packed_width,
        ),
        device="cuda",
        dtype=torch.bfloat16,
    )

    with pytest.raises(
        ValueError,
        match="Expected hidden size",
    ):
        inkling_attention_projection(
            hidden_states=hidden_states,
            input_rms_weight=input_rms_weight,
            packed_qkv_weight=packed_qkv_weight,
            layout=layout,
        )


def test_attention_projection_rejects_wrong_weight_shape():
    layout = TEST_LAYOUT

    hidden_states = torch.randn(
        (4, layout.hidden_size),
        device="cuda",
        dtype=torch.bfloat16,
    )

    input_rms_weight = torch.ones(
        layout.hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
    )

    wrong_weight = torch.randn(
        (
            layout.hidden_size,
            layout.packed_width - 1,
        ),
        device="cuda",
        dtype=torch.bfloat16,
    )

    with pytest.raises(
        ValueError,
        match="packed_qkv_weight",
    ):
        inkling_attention_projection(
            hidden_states=hidden_states,
            input_rms_weight=input_rms_weight,
            packed_qkv_weight=wrong_weight,
            layout=layout,
        )


def test_attention_projection_rejects_dtype_mismatch():
    layout = TEST_LAYOUT

    hidden_states = torch.randn(
        (4, layout.hidden_size),
        device="cuda",
        dtype=torch.bfloat16,
    )

    input_rms_weight = torch.ones(
        layout.hidden_size,
        device="cuda",
        dtype=torch.float16,
    )

    packed_qkv_weight = torch.randn(
        (
            layout.hidden_size,
            layout.packed_width,
        ),
        device="cuda",
        dtype=torch.bfloat16,
    )

    with pytest.raises(
        ValueError,
        match="same dtype",
    ):
        inkling_attention_projection(
            hidden_states=hidden_states,
            input_rms_weight=input_rms_weight,
            packed_qkv_weight=packed_qkv_weight,
            layout=layout,
        )