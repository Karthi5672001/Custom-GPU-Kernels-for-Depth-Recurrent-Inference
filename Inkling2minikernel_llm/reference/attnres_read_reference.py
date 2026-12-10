"""Independent PyTorch reference for current-depth AttnRes reads.

Given ``S`` visible source states per token, a single reader query and an
RMSNorm epsilon, compute:

.. math::

    \\hat v_j = v_j \\operatorname{rsqrt}
        \\left(\\operatorname{mean}(v_j^2) + \\epsilon\\right)

    a_j = \\frac{q^\\top \\hat v_j}{\\sqrt{d}}

    \\alpha = \\operatorname{softmax}(a)

    x = \\sum_j \\alpha_j \\hat v_j

Source order is the caller's responsibility and is preserved exactly:
source 0 is ``v0``, followed by completed block sums in block order, followed
by the active block sum.  The reference never reorders sources.

All reductions and the softmax are performed in FP32.  ``normalised_states``
and ``mixed_state`` are returned in the input dtype, matching the planned
Triton kernel output contract.  ``scores`` and ``weights`` are always FP32.
"""

from __future__ import annotations

import math

import torch

from loop.contract import CONTRACT

_ALLOWED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)


def attnres_read_reference(
    visible_states: torch.Tensor,
    reader_query: torch.Tensor,
    epsilon: float = 1e-6,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute one current-depth AttnRes read.

    Parameters
    ----------
    visible_states:
        ``[T, S, 2304]`` source states in documented source order.
    reader_query:
        ``[2304]`` reader query shared by all tokens.
    epsilon:
        Positive RMSNorm epsilon.

    Returns
    -------
    normalised_states:
        ``[T, S, 2304]`` in the input dtype.
    scores:
        ``[T, S]`` FP32 pre-softmax scores.
    weights:
        ``[T, S]`` FP32 softmax weights.
    mixed_state:
        ``[T, 2304]`` in the input dtype.
    """
    _validate_inputs(visible_states, reader_query, epsilon)

    dtype = visible_states.dtype
    hidden_size = visible_states.shape[-1]

    states_fp32 = visible_states.to(torch.float32)
    query_fp32 = reader_query.to(torch.float32)

    mean_square = torch.mean(
        states_fp32 * states_fp32,
        dim=-1,
        keepdim=True,
    )
    inverse_rms = torch.rsqrt(mean_square + epsilon)

    # Keep the normalised sources in FP32 for scoring and mixing.  Only the
    # externally visible normalised tensor is rounded to the input dtype.
    normalised_fp32 = states_fp32 * inverse_rms

    scores = torch.einsum(
        "tsd,d->ts",
        normalised_fp32,
        query_fp32,
    )
    scores = scores / math.sqrt(hidden_size)

    weights = torch.softmax(scores, dim=-1)

    mixed_fp32 = torch.einsum(
        "ts,tsd->td",
        weights,
        normalised_fp32,
    )

    normalised_states = normalised_fp32.to(dtype)
    mixed_state = mixed_fp32.to(dtype)

    return normalised_states, scores, weights, mixed_state


def _validate_inputs(
    visible_states: torch.Tensor,
    reader_query: torch.Tensor,
    epsilon: float,
) -> None:
    if not isinstance(visible_states, torch.Tensor):
        raise TypeError("visible_states must be a torch.Tensor")

    if not isinstance(reader_query, torch.Tensor):
        raise TypeError("reader_query must be a torch.Tensor")

    if visible_states.ndim != 3:
        raise ValueError(
            "visible_states must have shape [T, S, hidden_size]"
        )

    num_tokens, num_sources, hidden_size = visible_states.shape

    if num_tokens <= 0:
        raise ValueError("visible_states must contain at least one token")

    if num_sources <= 0:
        raise ValueError("visible_states must contain at least one source")

    if hidden_size != CONTRACT.hidden_size:
        raise ValueError(
            "visible_states hidden size must be "
            f"{CONTRACT.hidden_size}, received {hidden_size}"
        )

    if visible_states.dtype not in _ALLOWED_DTYPES:
        raise TypeError(
            "visible_states must use FP16, BF16 or FP32, "
            f"received {visible_states.dtype}"
        )

    if reader_query.ndim != 1:
        raise ValueError(
            "reader_query must have shape [hidden_size]"
        )

    if reader_query.shape[0] != hidden_size:
        raise ValueError(
            "reader_query length must match visible_states hidden size"
        )

    if reader_query.dtype not in _ALLOWED_DTYPES:
        raise TypeError(
            "reader_query must use FP16, BF16 or FP32, "
            f"received {reader_query.dtype}"
        )

    if reader_query.dtype != visible_states.dtype:
        raise TypeError(
            "reader_query and visible_states must use the same dtype"
        )

    if reader_query.device != visible_states.device:
        raise ValueError(
            "reader_query and visible_states must be on the same device"
        )

    if visible_states.stride(-1) != 1:
        raise ValueError(
            "visible_states must be contiguous along the hidden dimension"
        )

    if reader_query.stride(-1) != 1:
        raise ValueError(
            "reader_query must be contiguous along the hidden dimension"
        )

    if isinstance(epsilon, bool) or not isinstance(
        epsilon, (int, float)
    ):
        raise TypeError("epsilon must be a real scalar")

    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and greater than zero")


__all__ = ["attnres_read_reference"]
