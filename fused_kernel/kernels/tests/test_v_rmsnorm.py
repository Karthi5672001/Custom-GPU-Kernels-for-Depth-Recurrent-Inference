"""
Correctness tests for v_rmsnorm.py.
"""

import pytest
import torch

from fused_kernel.kernels.v_rmsnorm import v_rmsnorm


HEAD_DIMENSION = 128
NUM_KV_HEADS = 8


def v_rmsnorm_reference(
    value: torch.Tensor,
    weight: torch.Tensor | None,
    epsilon: float,
) -> torch.Tensor:
    """
    Independent FP32 PyTorch reference.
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
        output = output * weight.float().view(
            1,
            1,
            -1,
        )

    return output.to(value.dtype)


@pytest.mark.parametrize(
    "num_tokens",
    [
        1,
        4,
        17,
        128,
        512,
    ],
)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ],
)
@pytest.mark.parametrize(
    "use_weight",
    [
        False,
        True,
    ],
)
def test_v_rmsnorm_random(
    num_tokens: int,
    dtype: torch.dtype,
    use_weight: bool,
):
    torch.manual_seed(0)

    value = torch.randn(
        (
            num_tokens,
            NUM_KV_HEADS,
            HEAD_DIMENSION,
        ),
        device="cuda",
        dtype=dtype,
    )

    if use_weight:
        weight = torch.randn(
            HEAD_DIMENSION,
            device="cuda",
            dtype=dtype,
        )
    else:
        weight = None

    epsilon = 1e-6

    expected = v_rmsnorm_reference(
        value,
        weight,
        epsilon,
    )

    actual = v_rmsnorm(
        value,
        weight=weight,
        epsilon=epsilon,
    )

    assert actual.shape == value.shape
    assert actual.dtype == value.dtype
    assert torch.isfinite(actual).all()

    if dtype == torch.float32:
        rtol, atol = 1e-5, 1e-5
    elif dtype == torch.float16:
        rtol, atol = 3e-3, 3e-3
    else:
        rtol, atol = 2e-2, 2e-2

    torch.testing.assert_close(
        actual,
        expected,
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ],
)
def test_weight_free_output_rms(dtype: torch.dtype):
    torch.manual_seed(0)

    value = torch.randn(
        (16, NUM_KV_HEADS, HEAD_DIMENSION),
        device="cuda",
        dtype=dtype,
    )

    actual = v_rmsnorm(
        value,
        weight=None,
        epsilon=1e-6,
    )

    output_rms = torch.sqrt(
        torch.mean(
            actual.float() * actual.float(),
            dim=-1,
        )
    )

    tolerance = (
        1e-4
        if dtype == torch.float32
        else 1e-2
    )

    torch.testing.assert_close(
        output_rms,
        torch.ones_like(output_rms),
        rtol=tolerance,
        atol=tolerance,
    )


def test_v_rmsnorm_zero_vector():
    epsilon = 1e-6

    value = torch.zeros(
        (4, NUM_KV_HEADS, HEAD_DIMENSION),
        device="cuda",
        dtype=torch.float32,
    )

    actual = v_rmsnorm(
        value,
        weight=None,
        epsilon=epsilon,
    )

    assert torch.count_nonzero(actual) == 0
    assert torch.isfinite(actual).all()


@pytest.mark.parametrize(
    "constant",
    [
        1e-3,
        1.0,
        10.0,
        1000.0,
    ],
)
def test_v_rmsnorm_constant_vectors(
    constant: float,
):
    value = torch.full(
        (2, NUM_KV_HEADS, HEAD_DIMENSION),
        constant,
        device="cuda",
        dtype=torch.float32,
    )

    expected = v_rmsnorm_reference(
        value,
        weight=None,
        epsilon=1e-6,
    )

    actual = v_rmsnorm(
        value,
        weight=None,
        epsilon=1e-6,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-5,
    )