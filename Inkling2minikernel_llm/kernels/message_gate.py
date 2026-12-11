"""Composed message-gate path and the three-stream Q/K/V gate path.

``message_gate`` composes the validated down (Milestone 8) and up/mix
(Milestone 9) kernels for one gate.  ``three_gate_qkv`` runs it
independently for Q, K and V sharing the same current mix;
``grouped_three_gate_qkv`` runs the batched grouped kernels for the same
computation.  Both are validated against three calls of the Milestone 7
reference.
"""

from __future__ import annotations

import torch

from kernels.message_gate_down import (
    grouped_message_gate_down,
    message_gate_down,
)
from kernels.message_gate_up_mix import (
    grouped_message_gate_up_mix,
    message_gate_up_mix,
)
from loop.contract import CONTRACT, CrossPassStream

_HIDDEN_SIZE = CONTRACT.hidden_size
_GATE_RANK = CONTRACT.gate_rank
_QKV_STREAMS = (
    CrossPassStream.Q,
    CrossPassStream.K,
    CrossPassStream.V,
)


def message_gate(
    current_mix: torch.Tensor,
    message: torch.Tensor,
    down_weight: torch.Tensor,
    forget_weight: torch.Tensor,
    gain_weight: torch.Tensor,
    epsilon: float = 1e-6,
    *,
    return_debug: bool = False,
):
    """One composed gate: down projection followed by up projection + mix.

    Production mode returns only ``mixed``.  Debug mode returns the
    Milestone 7 reference tuple
    ``(x_norm, m_norm, z, forget_raw, gain_raw, kappa, gamma, mixed)``.
    """
    if return_debug:
        z, inv_x, inv_m = message_gate_down(
            current_mix,
            message,
            down_weight,
            epsilon=epsilon,
            return_debug=True,
        )
        mixed, forget_raw, gain_raw, kappa, gamma = message_gate_up_mix(
            current_mix,
            message,
            z,
            forget_weight,
            gain_weight,
            return_debug=True,
        )
        dtype = current_mix.dtype
        x_norm = (current_mix.float() * inv_x[:, None]).to(dtype)
        m_norm = (message.float() * inv_m[:, None]).to(dtype)
        return (
            x_norm,
            m_norm,
            z,
            forget_raw,
            gain_raw,
            kappa,
            gamma,
            mixed,
        )

    z = message_gate_down(
        current_mix, message, down_weight, epsilon=epsilon
    )
    return message_gate_up_mix(
        current_mix, message, z, forget_weight, gain_weight
    )


def _validate_three_gate_inputs(
    current_mix, messages, down_weights, forget_weights, gain_weights
):
    if not isinstance(current_mix, torch.Tensor):
        raise TypeError("current_mix must be a torch.Tensor")
    if current_mix.ndim != 2 or current_mix.shape[1] != _HIDDEN_SIZE:
        raise ValueError("current_mix must have shape [T, 2304]")
    if messages.ndim != 3 or tuple(messages.shape[1:]) != (
        len(_QKV_STREAMS),
        _HIDDEN_SIZE,
    ):
        raise ValueError(
            f"messages must have shape [T, {len(_QKV_STREAMS)}, 2304]"
        )
    if messages.shape[0] != current_mix.shape[0]:
        raise ValueError("messages token count must match current_mix")
    if tuple(down_weights.shape) != (
        len(_QKV_STREAMS),
        _GATE_RANK,
        CONTRACT.gate_down_width,
    ):
        raise ValueError(
            f"down_weights must have shape [{len(_QKV_STREAMS)}, "
            f"{_GATE_RANK}, {CONTRACT.gate_down_width}]"
        )
    for name, weights in (
        ("forget_weights", forget_weights),
        ("gain_weights", gain_weights),
    ):
        if tuple(weights.shape) != (
            len(_QKV_STREAMS),
            _HIDDEN_SIZE,
            _GATE_RANK,
        ):
            raise ValueError(
                f"{name} must have shape [{len(_QKV_STREAMS)}, "
                f"{_HIDDEN_SIZE}, {_GATE_RANK}]"
            )


# Measured crossover (warm, RTX 5090): grouped wins at T <= 256
# (e.g. 0.050 vs 0.157 ms at T=1, 0.134 vs 0.158 ms at T=256) and loses
# at T=512 (0.277 vs 0.190 ms) due to redundant current-mix loads.
_GROUPED_MAX_TOKENS = 256


def three_gate_qkv(
    current_mix: torch.Tensor,
    messages: torch.Tensor,
    down_weights: torch.Tensor,
    forget_weights: torch.Tensor,
    gain_weights: torch.Tensor,
    epsilon: float = 1e-6,
    *,
    dispatch: str = "auto",
) -> torch.Tensor:
    """Q/K/V gates sharing the current mix, with measured dispatch.

    ``messages: [T, 3, 2304]`` in Q/K/V order; weights stacked as
    ``[3, ...]`` in the same order.  Returns ``[T, 3, 2304]``.

    ``dispatch="auto"`` (default) uses the grouped kernels for
    ``T <= 256`` and the independent per-stream path above that;
    ``"independent"``/``"grouped"`` force a path.
    """
    if dispatch not in ("auto", "independent", "grouped"):
        raise ValueError(
            f"dispatch must be 'auto', 'independent' or 'grouped', "
            f"received {dispatch!r}"
        )
    _validate_three_gate_inputs(
        current_mix, messages, down_weights, forget_weights, gain_weights
    )
    if dispatch == "grouped" or (
        dispatch == "auto"
        and current_mix.shape[0] <= _GROUPED_MAX_TOKENS
    ):
        return grouped_three_gate_qkv(
            current_mix,
            messages,
            down_weights,
            forget_weights,
            gain_weights,
            epsilon=epsilon,
        )
    outputs = [
        message_gate(
            current_mix,
            messages[:, int(stream)],
            down_weights[int(stream)],
            forget_weights[int(stream)],
            gain_weights[int(stream)],
            epsilon=epsilon,
        )
        for stream in _QKV_STREAMS
    ]
    return torch.stack(outputs, dim=1)


def grouped_three_gate_qkv(
    current_mix: torch.Tensor,
    messages: torch.Tensor,
    down_weights: torch.Tensor,
    forget_weights: torch.Tensor,
    gain_weights: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Grouped Q/K/V gates via the batched down/up kernels.

    Same inputs and outputs as :func:`three_gate_qkv`; validated to match
    the independent path.
    """
    _validate_three_gate_inputs(
        current_mix, messages, down_weights, forget_weights, gain_weights
    )
    z = grouped_message_gate_down(
        current_mix, messages, down_weights, epsilon=epsilon
    )
    return grouped_message_gate_up_mix(
        current_mix, messages, z, forget_weights, gain_weights
    )


__all__ = [
    "grouped_three_gate_qkv",
    "message_gate",
    "three_gate_qkv",
]
