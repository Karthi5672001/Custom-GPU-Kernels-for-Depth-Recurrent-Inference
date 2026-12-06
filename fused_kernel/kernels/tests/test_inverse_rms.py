"""
Correctness tests for inverse_rms.py.
"""

import pytest
import torch

from fused_kernel.kernels.inverse_rms import inverse_rms


def inverse_rms_reference(
    x: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """
    Independent FP32 PyTorch reference.
    """
    x_fp32 = x.float()

    return torch.rsqrt(
        torch.mean(
            x_fp32 * x_fp32,
            dim=-1,
        )
        + epsilon
    )


def tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-5, 1e-6

    if dtype == torch.float16:
        return 2e-3, 2e-3

    if dtype == torch.bfloat16:
        return 1e-2, 1e-2

    raise ValueError(f"Unsupported dtype: {dtype}")


@pytest.mark.parametrize(
    "num_tokens,hidden_size",
    [
        (1, 128),
        (4, 256),
        (16, 2304),
        (17, 2304),
        (128, 2304),
        (512, 2304),
        (16, 4096),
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
def test_inverse_rms_random(
    num_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
):
    torch.manual_seed(0)

    x = torch.randn(
        (num_tokens, hidden_size),
        device="cuda",
        dtype=dtype,
    )

    epsilon = 1e-6

    expected = inverse_rms_reference(
        x,
        epsilon,
    )

    actual = inverse_rms(
        x,
        epsilon=epsilon,
    )

    assert actual.shape == (num_tokens,)
    assert actual.dtype == torch.float32
    assert actual.device == x.device
    assert torch.isfinite(actual).all()

    rtol, atol = tolerances(dtype)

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
def test_inverse_rms_zero_rows(dtype: torch.dtype):
    epsilon = 1e-6

    x = torch.zeros(
        (4, 2304),
        device="cuda",
        dtype=dtype,
    )

    actual = inverse_rms(
        x,
        epsilon=epsilon,
    )

    expected_value = epsilon ** -0.5

    expected = torch.full(
        (4,),
        expected_value,
        device="cuda",
        dtype=torch.float32,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize(
    "value",
    [
        1e-3,
        1.0,
        10.0,
        100.0,
    ],
)
def test_inverse_rms_constant_rows(value: float):
    epsilon = 1e-6

    x = torch.full(
        (8, 2304),
        value,
        device="cuda",
        dtype=torch.float32,
    )

    expected = inverse_rms_reference(
        x,
        epsilon,
    )

    actual = inverse_rms(
        x,
        epsilon=epsilon,
    )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6,
    )


def test_inverse_rms_rejects_non_cuda_input():
    x = torch.randn(
        (4, 2304),
        dtype=torch.float32,
    )

    with pytest.raises(ValueError):
        inverse_rms(x)


def test_inverse_rms_rejects_wrong_rank():
    x = torch.randn(
        (2, 3, 2304),
        device="cuda",
        dtype=torch.float32,
    )

    with pytest.raises(ValueError):
        inverse_rms(x)