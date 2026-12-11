"""Independent PyTorch reference for a single message gate.

One gate (initially the Q gate for physical layer 6) mixes a current-depth
state ``x`` with a cross-pass message ``m`` through a rank-64 bottleneck:

.. math::

    \\hat x = \\operatorname{RMSNorm}_0(x), \\qquad
    \\hat m = \\operatorname{RMSNorm}_0(m)

    z = P [\\hat x; \\hat m]

    \\kappa = 1 - \\tanh(Fz), \\qquad \\gamma = \\tanh(Gz)

    x' = \\kappa \\odot x + \\gamma \\odot m

with parameter shapes ``P: [64, 4608]``, ``F: [2304, 64]``,
``G: [2304, 64]`` and **no bias anywhere**.  RMSNorm here is
parameter-free (no learned weight).

All arithmetic is FP32.  ``x_norm``, ``m_norm`` and ``mixed`` are returned
in the input dtype; the bottleneck/controller internals (``z``,
``forget_raw``, ``gain_raw``, ``kappa``, ``gamma``) are FP32.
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

HIDDEN_SIZE = CONTRACT.hidden_size
GATE_RANK = CONTRACT.gate_rank
GATE_DOWN_WIDTH = CONTRACT.gate_down_width


def message_gate_reference(
    current_mix: torch.Tensor,
    message: torch.Tensor,
    down_weight: torch.Tensor,
    forget_weight: torch.Tensor,
    gain_weight: torch.Tensor,
    epsilon: float = 1e-6,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Apply one message gate.

    Parameters
    ----------
    current_mix:
        ``[T, 2304]`` current-depth mixed state ``x``.
    message:
        ``[T, 2304]`` stream-specific cross-pass message ``m``.
    down_weight:
        ``P`` with shape ``[64, 4608]``; no bias.
    forget_weight:
        ``F`` with shape ``[2304, 64]``; no bias.
    gain_weight:
        ``G`` with shape ``[2304, 64]``; no bias.
    epsilon:
        Positive RMSNorm epsilon for both parameter-free normalisations.

    Returns
    -------
    x_norm, m_norm:
        ``[T, 2304]`` parameter-free RMSNorms, input dtype.
    z:
        ``[T, 64]`` FP32 bottleneck activations.
    forget_raw, gain_raw:
        ``[T, 2304]`` FP32 pre-tanh controller outputs ``Fz`` / ``Gz``.
    kappa, gamma:
        ``[T, 2304]`` FP32 gates ``1 - tanh(forget_raw)`` /
        ``tanh(gain_raw)``.
    mixed:
        ``[T, 2304]`` ``kappa * x + gamma * m``, input dtype.
    """
    _validate_inputs(
        current_mix,
        message,
        down_weight,
        forget_weight,
        gain_weight,
        epsilon,
    )

    dtype = current_mix.dtype

    x_fp32 = current_mix.to(torch.float32)
    m_fp32 = message.to(torch.float32)

    x_norm_fp32 = x_fp32 * torch.rsqrt(
        torch.mean(x_fp32 * x_fp32, dim=-1, keepdim=True) + epsilon
    )
    m_norm_fp32 = m_fp32 * torch.rsqrt(
        torch.mean(m_fp32 * m_fp32, dim=-1, keepdim=True) + epsilon
    )

    concat_fp32 = torch.cat((x_norm_fp32, m_norm_fp32), dim=-1)
    z = concat_fp32 @ down_weight.to(torch.float32).transpose(0, 1)

    forget_raw = z @ forget_weight.to(torch.float32).transpose(0, 1)
    gain_raw = z @ gain_weight.to(torch.float32).transpose(0, 1)

    kappa = 1.0 - torch.tanh(forget_raw)
    gamma = torch.tanh(gain_raw)

    mixed_fp32 = kappa * x_fp32 + gamma * m_fp32

    return (
        x_norm_fp32.to(dtype),
        m_norm_fp32.to(dtype),
        z,
        forget_raw,
        gain_raw,
        kappa,
        gamma,
        mixed_fp32.to(dtype),
    )


def _validate_state_tensor(
    tensor: torch.Tensor,
    name: str,
    reference: torch.Tensor,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tensor.ndim != 2:
        raise ValueError(f"{name} must have shape [T, hidden_size]")
    if tensor.shape[1] != HIDDEN_SIZE:
        raise ValueError(
            f"{name} hidden size must be {HIDDEN_SIZE}, "
            f"received {tensor.shape[1]}"
        )
    if tensor.shape != reference.shape:
        raise ValueError(
            f"{name} shape must match current_mix shape "
            f"{tuple(reference.shape)}, received {tuple(tensor.shape)}"
        )
    if tensor.dtype != reference.dtype:
        raise TypeError(f"{name} must use the same dtype as current_mix")
    if tensor.device != reference.device:
        raise ValueError(
            f"{name} and current_mix must be on the same device"
        )
    if tensor.stride(-1) != 1:
        raise ValueError(
            f"{name} must be contiguous along the hidden dimension"
        )


def _validate_weight_tensor(
    tensor: torch.Tensor,
    name: str,
    expected_shape: tuple[int, int],
    reference: torch.Tensor,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(
            f"{name} must have shape {expected_shape} "
            f"(no bias), received {tuple(tensor.shape)}"
        )
    if tensor.dtype != reference.dtype:
        raise TypeError(f"{name} must use the same dtype as current_mix")
    if tensor.device != reference.device:
        raise ValueError(
            f"{name} and current_mix must be on the same device"
        )
    if tensor.stride(-1) != 1:
        raise ValueError(
            f"{name} must be contiguous along the hidden dimension"
        )


def _validate_inputs(
    current_mix: torch.Tensor,
    message: torch.Tensor,
    down_weight: torch.Tensor,
    forget_weight: torch.Tensor,
    gain_weight: torch.Tensor,
    epsilon: float,
) -> None:
    if not isinstance(current_mix, torch.Tensor):
        raise TypeError("current_mix must be a torch.Tensor")
    if current_mix.ndim != 2:
        raise ValueError("current_mix must have shape [T, hidden_size]")
    if current_mix.shape[0] <= 0:
        raise ValueError("current_mix must contain at least one token")
    if current_mix.shape[1] != HIDDEN_SIZE:
        raise ValueError(
            f"current_mix hidden size must be {HIDDEN_SIZE}, "
            f"received {current_mix.shape[1]}"
        )
    if current_mix.dtype not in _ALLOWED_DTYPES:
        raise TypeError(
            "current_mix must use FP16, BF16 or FP32, "
            f"received {current_mix.dtype}"
        )
    if current_mix.stride(-1) != 1:
        raise ValueError(
            "current_mix must be contiguous along the hidden dimension"
        )

    _validate_state_tensor(message, "message", current_mix)
    _validate_weight_tensor(
        down_weight,
        "down_weight",
        (GATE_RANK, GATE_DOWN_WIDTH),
        current_mix,
    )
    _validate_weight_tensor(
        forget_weight,
        "forget_weight",
        (HIDDEN_SIZE, GATE_RANK),
        current_mix,
    )
    _validate_weight_tensor(
        gain_weight,
        "gain_weight",
        (HIDDEN_SIZE, GATE_RANK),
        current_mix,
    )

    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise TypeError("epsilon must be a real scalar")
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and greater than zero")


__all__ = ["message_gate_reference"]
