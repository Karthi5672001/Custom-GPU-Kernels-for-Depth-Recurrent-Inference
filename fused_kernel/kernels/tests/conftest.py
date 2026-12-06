"""
Shared pytest configuration for Triton kernel tests.
"""

import pytest
import torch


def pytest_collection_modifyitems(config, items):
    """
    Skip GPU tests when CUDA is unavailable.
    """
    if torch.cuda.is_available():
        return

    skip_cuda = pytest.mark.skip(
        reason="CUDA-capable GPU is required"
    )

    for item in items:
        item.add_marker(skip_cuda)


@pytest.fixture(scope="session", autouse=True)
def configure_pytorch():
    """
    Configure deterministic test behaviour where practical.
    """
    torch.manual_seed(0)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

        # Disable TF32 for tighter FP32 reference comparisons.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


@pytest.fixture(
    params=[
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ]
)
def floating_dtype(request):
    return request.param