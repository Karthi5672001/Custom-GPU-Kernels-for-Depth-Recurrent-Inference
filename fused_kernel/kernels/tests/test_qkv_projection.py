"""
Correctness tests for qkv_projection.py.
"""

import pytest
import torch
import torch.nn.functional as functional

from fused_kernel.kernels.qkv_projection import (
    QKVLayout,
    create_packed_weight,
    fused_rms_qkv_projection,
    split_packed_qkv,
)


TEST_LAYOUT = QKVLayout(
    hidden_size=2304,
    num_query_heads=24,
    num_key_value_heads=8,
    head_dimension=128,
)


def inverse_rms_reference(
    x: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    x_fp32 = x.float()

    return torch.rsqrt(
        torch.mean(
            x_fp32 * x_fp32,
            dim=-1,
        )
        + epsilon
    )


def separate_projection_reference(
    x: torch.Tensor,
    inverse_rms: torch.Tensor,
    rms_weight: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    v_weight: torch.Tensor,
) -> torch.Tensor:
    """
    Independent reference using separate PyTorch projections.

    PyTorch linear weights use:
        [output_features, input_features]
    """
    normalised_x = (
        x.float()
        * inverse_rms.float()[:, None]
        * rms_weight.float()[None, :]
    )

    q = functional.linear(
        normalised_x,
        q_weight.float(),
    )

    k = functional.linear(
        normalised_x,
        k_weight.float(),
    )

    v = functional.linear(
        normalised_x,
        v_weight.float(),
    )

    return torch.cat(
        (q, k, v),
        dim=-1,
    )


@pytest.mark.parametrize(
    "num_tokens",
    [
        1,
        3,
        16,
        17,
        64,
        129,
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
    ],
)
def test_qkv_projection_random(
    num_tokens: int,
    dtype: torch.dtype,
):
    torch.manual_seed(0)

    layout = TEST_LAYOUT
    device = torch.device("cuda")

    x = torch.randn(
        (num_tokens, layout.hidden_size),
        device=device,
        dtype=dtype,
    )

    rms_weight = torch.randn(
        layout.hidden_size,
        device=device,
        dtype=dtype,
    )

    q_weight = torch.randn(
        (layout.q_width, layout.hidden_size),
        device=device,
        dtype=dtype,
    ) * 0.02

    k_weight = torch.randn(
        (layout.k_width, layout.hidden_size),
        device=device,
        dtype=dtype,
    ) * 0.02

    v_weight = torch.randn(
        (layout.v_width, layout.hidden_size),
        device=device,
        dtype=dtype,
    ) * 0.02

    packed_weight = create_packed_weight(
        q_weight,
        k_weight,
        v_weight,
    )

    inverse_rms = inverse_rms_reference(
        x,
        epsilon=1e-6,
    )

    expected = separate_projection_reference(
        x,
        inverse_rms,
        rms_weight,
        q_weight,
        k_weight,
        v_weight,
    )

    actual = fused_rms_qkv_projection(
        x,
        inverse_rms,
        rms_weight,
        packed_weight,
    )

    assert actual.shape == (
        num_tokens,
        layout.packed_width,
    )

    assert actual.dtype == dtype
    assert torch.isfinite(actual).all()

    if dtype == torch.float16:
        rtol, atol = 2e-2, 2e-2
    else:
        rtol, atol = 3e-2, 3e-2

    torch.testing.assert_close(
        actual.float(),
        expected.float(),
        rtol=rtol,
        atol=atol,
    )


def test_packed_weight_order():
    """
    Use constant weights to make incorrect Q/K/V ordering obvious.
    """
    layout = TEST_LAYOUT
    device = torch.device("cuda")

    q_weight = torch.full(
        (layout.q_width, layout.hidden_size),
        1.0,
        device=device,
    )

    k_weight = torch.full(
        (layout.k_width, layout.hidden_size),
        2.0,
        device=device,
    )

    v_weight = torch.full(
        (layout.v_width, layout.hidden_size),
        3.0,
        device=device,
    )

    packed = create_packed_weight(
        q_weight,
        k_weight,
        v_weight,
    )

    assert packed.shape == (
        layout.hidden_size,
        layout.packed_width,
    )

    torch.testing.assert_close(
        packed[:, layout.q_slice],
        torch.ones_like(packed[:, layout.q_slice]),
    )

    torch.testing.assert_close(
        packed[:, layout.k_slice],
        torch.full_like(
            packed[:, layout.k_slice],
            2.0,
        ),
    )

    torch.testing.assert_close(
        packed[:, layout.v_slice],
        torch.full_like(
            packed[:, layout.v_slice],
            3.0,
        ),
    )


def test_split_packed_qkv_shapes():
    layout = TEST_LAYOUT
    num_tokens = 7

    packed_qkv = torch.randn(
        (num_tokens, layout.packed_width),
        device="cuda",
        dtype=torch.bfloat16,
    )

    q, k, v = split_packed_qkv(
        packed_qkv,
        layout,
    )

    assert q.shape == (
        num_tokens,
        layout.num_query_heads,
        layout.head_dimension,
    )

    assert k.shape == (
        num_tokens,
        layout.num_key_value_heads,
        layout.head_dimension,
    )

    assert v.shape == (
        num_tokens,
        layout.num_key_value_heads,
        layout.head_dimension,
    )


def test_split_packed_qkv_preserves_values():
    """
    Confirm that splitting does not mix Q, K and V regions.
    """
    layout = TEST_LAYOUT
    num_tokens = 2

    packed_qkv = torch.empty(
        (num_tokens, layout.packed_width),
        device="cuda",
        dtype=torch.float32,
    )

    packed_qkv[:, layout.q_slice] = 1.0
    packed_qkv[:, layout.k_slice] = 2.0
    packed_qkv[:, layout.v_slice] = 3.0

    q, k, v = split_packed_qkv(
        packed_qkv,
        layout,
    )

    assert torch.all(q == 1.0)
    assert torch.all(k == 2.0)
    assert torch.all(v == 3.0)