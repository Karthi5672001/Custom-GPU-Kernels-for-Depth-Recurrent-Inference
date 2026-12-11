"""Independent PyTorch reference for cross-pass B2/B3 reads.

Passes 2 and 3 of the core loop read the *previous* pass's frozen B2 and
B3 block sums through four stream-specific reader queries:

.. math::

    \\hat B_2 = B_2 \\operatorname{rsqrt}
        \\left(\\operatorname{mean}(B_2^2) + \\epsilon\\right)

    \\hat B_3 = B_3 \\operatorname{rsqrt}
        \\left(\\operatorname{mean}(B_3^2) + \\epsilon\\right)

    a_{s,j} = \\frac{u_s^\\top \\hat B_j}{\\sqrt{d}},
    \\qquad
    [\\beta_{s,2}, \\beta_{s,3}] = \\operatorname{softmax}([a_{s,2}, a_{s,3}])

    m_s = \\beta_{s,2} \\hat B_2 + \\beta_{s,3} \\hat B_3

Source order is fixed: source 0 is previous B2, source 1 is previous B3.
Swapping the inputs swaps the score/weight columns and leaves the messages
unchanged; nothing is reordered internally.

Stream order is :class:`loop.contract.CrossPassStream` (Q=0, K=1, V=2,
MOE=3).  Checkpoint conversion must reorder stored queries into this order
once at load time.

All reductions and the softmax are FP32.  ``normalised_sources`` and
``messages`` are returned in the input dtype; ``scores`` and ``weights``
are FP32.
"""

from __future__ import annotations

import math

import torch

from loop.contract import (
    CONTRACT,
    NUM_CROSS_PASS_STREAMS,
)

_ALLOWED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)


def cross_pass_read_reference(
    previous_b2: torch.Tensor,
    previous_b3: torch.Tensor,
    queries: torch.Tensor,
    epsilon: float = 1e-6,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute the four cross-pass messages for one token batch.

    Parameters
    ----------
    previous_b2:
        ``[T, 2304]`` frozen previous-pass B2 sums.
    previous_b3:
        ``[T, 2304]`` frozen previous-pass B3 sums.
    queries:
        ``[4, 2304]`` reader queries in Q, K, V, MoE order
        (:class:`loop.contract.CrossPassStream`).
    epsilon:
        Positive RMSNorm epsilon.

    Returns
    -------
    normalised_sources:
        ``[T, 2, 2304]`` in the input dtype; source 0 is B2, source 1 B3.
    scores:
        ``[T, 4, 2]`` FP32 pre-softmax scores.
    weights:
        ``[T, 4, 2]`` FP32 softmax weights over the source axis.
    messages:
        ``[T, 4, 2304]`` in the input dtype, one message per stream.
    """
    _validate_inputs(previous_b2, previous_b3, queries, epsilon)

    dtype = previous_b2.dtype
    hidden_size = previous_b2.shape[-1]

    sources_fp32 = torch.stack(
        (
            previous_b2.to(torch.float32),
            previous_b3.to(torch.float32),
        ),
        dim=1,
    )
    queries_fp32 = queries.to(torch.float32)

    mean_square = torch.mean(
        sources_fp32 * sources_fp32,
        dim=-1,
        keepdim=True,
    )
    normalised_fp32 = sources_fp32 * torch.rsqrt(
        mean_square + epsilon
    )

    scores = torch.einsum(
        "qd,tsd->tqs",
        queries_fp32,
        normalised_fp32,
    ) / math.sqrt(hidden_size)

    weights = torch.softmax(scores, dim=-1)

    messages_fp32 = torch.einsum(
        "tqs,tsd->tqd",
        weights,
        normalised_fp32,
    )

    normalised_sources = normalised_fp32.to(dtype)
    messages = messages_fp32.to(dtype)

    return normalised_sources, scores, weights, messages


def _validate_inputs(
    previous_b2: torch.Tensor,
    previous_b3: torch.Tensor,
    queries: torch.Tensor,
    epsilon: float,
) -> None:
    for name, tensor in (
        ("previous_b2", previous_b2),
        ("previous_b3", previous_b3),
        ("queries", queries),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")

    for name, tensor in (
        ("previous_b2", previous_b2),
        ("previous_b3", previous_b3),
    ):
        if tensor.ndim != 2:
            raise ValueError(f"{name} must have shape [T, hidden_size]")

        if tensor.shape[0] <= 0:
            raise ValueError(f"{name} must contain at least one token")

        if tensor.shape[1] != CONTRACT.hidden_size:
            raise ValueError(
                f"{name} hidden size must be {CONTRACT.hidden_size}, "
                f"received {tensor.shape[1]}"
            )

        if tensor.dtype not in _ALLOWED_DTYPES:
            raise TypeError(
                f"{name} must use FP16, BF16 or FP32, "
                f"received {tensor.dtype}"
            )

        if tensor.stride(-1) != 1:
            raise ValueError(
                f"{name} must be contiguous along the hidden dimension"
            )

    num_tokens = previous_b2.shape[0]

    if previous_b3.shape[0] != num_tokens:
        raise ValueError(
            "previous_b2 and previous_b3 must have the same token count"
        )

    if previous_b3.dtype != previous_b2.dtype:
        raise TypeError(
            "previous_b2 and previous_b3 must use the same dtype"
        )

    if previous_b3.device != previous_b2.device:
        raise ValueError(
            "previous_b2 and previous_b3 must be on the same device"
        )

    if queries.ndim != 2:
        raise ValueError(
            f"queries must have shape [{NUM_CROSS_PASS_STREAMS}, "
            "hidden_size]"
        )

    if queries.shape[0] != NUM_CROSS_PASS_STREAMS:
        raise ValueError(
            f"queries must contain {NUM_CROSS_PASS_STREAMS} streams "
            f"(Q, K, V, MOE), received {queries.shape[0]}"
        )

    if queries.shape[1] != CONTRACT.hidden_size:
        raise ValueError(
            "queries hidden size must be "
            f"{CONTRACT.hidden_size}, received {queries.shape[1]}"
        )

    if queries.dtype not in _ALLOWED_DTYPES:
        raise TypeError(
            "queries must use FP16, BF16 or FP32, "
            f"received {queries.dtype}"
        )

    if queries.dtype != previous_b2.dtype:
        raise TypeError(
            "queries and previous_b2 must use the same dtype"
        )

    if queries.device != previous_b2.device:
        raise ValueError(
            "queries and previous_b2 must be on the same device"
        )

    if queries.stride(-1) != 1:
        raise ValueError(
            "queries must be contiguous along the hidden dimension"
        )

    if isinstance(epsilon, bool) or not isinstance(
        epsilon, (int, float)
    ):
        raise TypeError("epsilon must be a real scalar")

    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and greater than zero")


__all__ = ["cross_pass_read_reference"]
