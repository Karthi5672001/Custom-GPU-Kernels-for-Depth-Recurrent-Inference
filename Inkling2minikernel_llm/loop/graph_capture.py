"""CUDA Graph capture for one core attention-input construction.

Fixed-shape decode-style capture (Milestone 19): the pipeline

    AttnRes read -> cross-pass read -> Q/K/V message gates ->
    stream inverse-RMS -> loop QKV projection -> packed postprocess

is captured once into a CUDA graph over static input buffers.  Replay
copies fresh inputs into the static buffers and replays the graph;
outputs are the graph's static tensors (clone them to retain).

Prefill (variable sequence length) stays on the ordinary dispatch path.
"""

from __future__ import annotations

import torch

from kernels.attnres_read import attnres_read
from kernels.cross_pass_read import cross_pass_read
from kernels.loop_qkv_projection import loop_qkv_projection
from kernels.message_gate import message_gate
from kernels.qkv_stream_inverse_rms import qkv_stream_inverse_rms
from loop.contract import CrossPassStream
from loop.loop_executor import (
    LayerParams,
    LoopExecutor,
    LoopFeatureFlags,
    _postprocess,
)


def attention_input_forward(
    current_sources: torch.Tensor,
    previous_b2: torch.Tensor,
    previous_b3: torch.Tensor,
    params: LayerParams,
) -> dict[str, torch.Tensor]:
    """Eager kernel-mode attention-input forward (also the capture body)."""
    current_mix = attnres_read(
        current_sources,
        params.attn_reader_query,
        epsilon=params.epsilon,
    )
    messages = cross_pass_read(
        previous_b2,
        previous_b3,
        params.cross_pass_queries,
        epsilon=params.epsilon,
    )

    mixed_streams = []
    for stream in (CrossPassStream.Q, CrossPassStream.K, CrossPassStream.V):
        down_w, forget_w, gain_w = params.gate_weights[stream.name]
        mixed_streams.append(
            message_gate(
                current_mix,
                messages[:, int(stream)],
                down_w,
                forget_w,
                gain_w,
                epsilon=params.epsilon,
            )
        )
    mixed_qkv = torch.stack(mixed_streams, dim=1)
    inverse_rms = qkv_stream_inverse_rms(
        mixed_qkv, epsilon=params.epsilon
    )

    weight_q, weight_k, weight_v = params.qkv_weights
    norm_q, norm_k, norm_v = params.stream_norm_weights
    packed = loop_qkv_projection(
        mixed_qkv[:, 0],
        mixed_qkv[:, 1],
        mixed_qkv[:, 2],
        inverse_rms[:, 0],
        inverse_rms[:, 1],
        inverse_rms[:, 2],
        norm_q,
        norm_k,
        norm_v,
        weight_q,
        weight_k,
        weight_v,
    )
    flags = LoopFeatureFlags(use_packed_qkv_postprocess=True)
    q, k, v = _postprocess(packed, params, flags)
    return {
        "current_mix": current_mix,
        "messages": messages,
        "mixed_qkv": mixed_qkv,
        "inverse_rms": inverse_rms,
        "packed_qkv": packed,
        "q": q,
        "k": k,
        "v": v,
    }


class AttentionInputGraph:
    """Captured attention-input forward over static buffers."""

    def __init__(
        self,
        current_sources: torch.Tensor,
        previous_b2: torch.Tensor,
        previous_b3: torch.Tensor,
        params: LayerParams,
    ) -> None:
        for name, tensor in (
            ("current_sources", current_sources),
            ("previous_b2", previous_b2),
            ("previous_b3", previous_b3),
        ):
            if not tensor.is_cuda:
                raise ValueError(f"{name} must be a CUDA tensor")
        if params.cross_pass_queries is None or params.gate_weights is None:
            raise ValueError(
                "graph capture requires gated core-layer params "
                "(cross_pass_queries and gate_weights)"
            )

        self._params = params
        self._sources = current_sources.detach().clone()
        self._prev_b2 = previous_b2.detach().clone()
        self._prev_b3 = previous_b3.detach().clone()

        # Warm up compilation/autotuning on a side stream (required for
        # graph capture of Triton autotuned kernels).
        warmup_stream = torch.cuda.Stream()
        warmup_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup_stream):
            for _ in range(3):
                attention_input_forward(
                    self._sources,
                    self._prev_b2,
                    self._prev_b3,
                    self._params,
                )
        torch.cuda.current_stream().wait_stream(warmup_stream)

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._outputs = attention_input_forward(
                self._sources,
                self._prev_b2,
                self._prev_b3,
                self._params,
            )

    def replay(
        self,
        current_sources: torch.Tensor,
        previous_b2: torch.Tensor,
        previous_b3: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Copy fresh inputs in and replay; outputs are static buffers."""
        if current_sources.shape != self._sources.shape:
            raise ValueError(
                f"current_sources shape {tuple(current_sources.shape)} does "
                f"not match captured shape {tuple(self._sources.shape)}"
            )
        if previous_b2.shape != self._prev_b2.shape:
            raise ValueError("previous_b2 shape does not match capture")
        if previous_b3.shape != self._prev_b3.shape:
            raise ValueError("previous_b3 shape does not match capture")

        self._sources.copy_(current_sources)
        self._prev_b2.copy_(previous_b2)
        self._prev_b3.copy_(previous_b3)
        self._graph.replay()
        return self._outputs


class FullScheduleGraph:
    """CUDA Graph capture of one full 48-visit executor schedule.

    The executor runs over a :class:`StaticLoopStateBank` sharing one
    static ``v0`` tensor, so replay with fresh ``v0`` (copied into the
    static buffer) re-executes the whole schedule correctly.  Records
    and the bank returned by :meth:`replay` reference graph-owned static
    tensors that the next replay overwrites -- clone anything retained.
    """

    def __init__(
        self,
        executor: "LoopExecutor",
        v0: torch.Tensor,
    ) -> None:
        if not v0.is_cuda:
            raise ValueError("v0 must be a CUDA tensor")

        self._executor = executor
        self._v0 = v0.detach().clone()

        # Warm up compilation/autotuning before capture.
        for _ in range(2):
            executor.run_full_schedule(
                self._v0, use_static_bank=True, retain_records=False
            )
        torch.cuda.synchronize()

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._records, self._bank = executor.run_full_schedule(
                self._v0, use_static_bank=True, retain_records=True
            )

    def replay(
        self, v0: torch.Tensor | None = None
    ) -> tuple[list, object]:
        """Replay the captured schedule, optionally with fresh ``v0``."""
        if v0 is not None:
            if v0.shape != self._v0.shape:
                raise ValueError(
                    f"v0 shape {tuple(v0.shape)} does not match captured "
                    f"shape {tuple(self._v0.shape)}"
                )
            self._v0.copy_(v0)
        self._graph.replay()
        return self._records, self._bank


__all__ = [
    "AttentionInputGraph",
    "FullScheduleGraph",
    "attention_input_forward",
]
