"""
Correctness tests for qk_clip.py.
"""

import math

import pytest
import torch

from fused_kernel.kernels.qk_clip import (
    clip_qk,
    l2_clip_heads,
)


CLIP_THRESHOLD = 16.0 * math.sqrt(2.0)
HEAD_DIMENSION = 128


def l2_clip_reference(
    tensor: torch.Tensor,
    clip_threshold: float,
    epsilon: float,
) -> torch.Tensor:
    """
    Independent FP32 PyTorch reference.
    """
    tensor_fp32 = tensor.float()

    norm = torch.linalg.vector_norm(
        tensor_fp32,
        ord=2,
        dim=-1,
        keepdim=True,
    )

    scale = torch.clamp(
        clip_threshold
        / torch.clamp(norm, min=epsilon),
        max=1.0,
    )

    return (
        tensor_fp32 * scale
    ).to(tensor.dtype)


@pytest.mark.parametrize(
    "num_tokens,num_heads",
    [
        (1, 1),
        (1, 8),
        (4, 24),
        (17, 24),
        (128, 8),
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
def test_l2_clip_random(
    num_tokens: int,
    num_heads: int,
    dtype: torch.dtype,
):
    torch.manual_seed(0)

    # Large scale ensures some vectors exceed the threshold.
    tensor = (
        torch.randn(
            (
                num_tokens,
                num_heads,
                HEAD_DIMENSION,
            ),
            device="cuda",
            dtype=dtype,
        )
        * 4.0
    )

    expected = l2_clip_reference(
        tensor,
        CLIP_THRESHOLD,
        epsilon=1e-6,
    )

    actual = l2_clip_heads(
        tensor,
        clip_threshold=CLIP_THRESHOLD,
        epsilon=1e-6,
    )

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

    output_norms = torch.linalg.vector_norm(
        actual.float(),
        ord=2,
        dim=-1,
    )

    norm_tolerance = (
        1e-4
        if dtype == torch.float32
        else 5e-2
    )

    assert (
        output_norms
        <= CLIP_THRESHOLD + norm_tolerance
    ).all()


def test_clip_edge_cases():
    tensor = torch.zeros(
        (4, 1, HEAD_DIMENSION),
        device="cuda",
        dtype=torch.float32,
    )

    # Zero norm.
    tensor[0, 0, :] = 0.0

    # Below threshold.
    tensor[1, 0, 0] = CLIP_THRESHOLD / 2.0

    # Exactly at threshold.
    tensor[2, 0, 0] = CLIP_THRESHOLD

    # Above threshold.
    tensor[3, 0, 0] = CLIP_THRESHOLD * 2.0

    actual = l2_clip_heads(
        tensor,
        clip_threshold=CLIP_THRESHOLD,
    )

    output_norms = torch.linalg.vector_norm(
        actual,
        ord=2,
        dim=-1,
    ).flatten()

    expected_norms = torch.tensor(
        [
            0.0,
            CLIP_THRESHOLD / 2.0,
            CLIP_THRESHOLD,
            CLIP_THRESHOLD,
        ],
        device="cuda",
        dtype=torch.float32,
    )

    torch.testing.assert_close(
        output_norms,
        expected_norms,
        rtol=1e-5,
        atol=1e-5,
    )

    # Below-threshold vector must be unchanged.
    torch.testing.assert_close(
        actual[1],
        tensor[1],
        rtol=1e-5,
        atol=1e-5,
    )


def test_clip_q_and_k_independently():
    torch.manual_seed(0)

    q = torch.randn(
        (4, 24, HEAD_DIMENSION),
        device="cuda",
        dtype=torch.bfloat16,
    ) * 4.0

    k = torch.randn(
        (4, 8, HEAD_DIMENSION),
        device="cuda",
        dtype=torch.bfloat16,
    ) * 4.0

    actual_q, actual_k = clip_qk(
        q,
        k,
        clip_threshold=CLIP_THRESHOLD,
    )

    expected_q = l2_clip_reference(
        q,
        CLIP_THRESHOLD,
        epsilon=1e-6,
    )

    expected_k = l2_clip_reference(
        k,
        CLIP_THRESHOLD,
        epsilon=1e-6,
    )

    torch.testing.assert_close(
        actual_q,
        expected_q,
        rtol=2e-2,
        atol=2e-2,
    )

    torch.testing.assert_close(
        actual_k,
        expected_k,
        rtol=2e-2,
        atol=2e-2,
    )
