"""Loop executor and attention/MoE input construction (Milestones 13-15).

The executor owns the 48-visit schedule, state-bank transitions and
input construction.  Per-visit attention and MoE *computation* remain
external callables supplied by the integrator (they are model components
outside this kernel project); everything up to their inputs -- current
AttnRes read, cross-pass read, message gates, stream inverse-RMS, loop
QKV projection and packed post-processing -- is built here, dispatching
to the Triton kernels when the feature flags are on (and tensors are on
CUDA) and to the independent PyTorch references otherwise.

Pass 1 (and prelude/coda) bypasses all message reads and gates exactly:
the three QKV streams all receive the current mix with the shared input
norm weight.  Passes 2-3 consume only the frozen previous-pass bank for
messages and reset current B2/B3 accumulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch

from kernels.attnres_read import attnres_read
from kernels.cross_pass_read import cross_pass_read
from kernels.loop_qkv_projection import (
    loop_qkv_projection,
    loop_qkv_projection_reference,
)
from kernels.cross_gate_down_fusion import fused_cross_gate_mixed
from kernels.message_gate import grouped_three_gate_qkv, message_gate
from kernels.qkv_fused_postprocess import fused_qkv_projection_postprocess
from kernels.qkv_m1_cuda import qkv_m1_cuda
from kernels.qkv_stream_inverse_rms import qkv_stream_norm_apply
from loop.contract import (
    CONTRACT,
    CORE_END,
    CORE_START,
    NUM_PASSES,
    CrossPassStream,
    validate_pass_for_layer,
)
from loop.state_bank import LoopStateBank, StaticLoopStateBank
from loop.visit_index import Visit, make_visit
from reference.attnres_read_reference import attnres_read_reference
from reference.cross_pass_read_reference import cross_pass_read_reference
from reference.gguf_loader import load_gate_weights
from reference.message_gate_reference import message_gate_reference

HIDDEN_SIZE = CONTRACT.hidden_size
_QKV_STREAMS = (CrossPassStream.Q, CrossPassStream.K, CrossPassStream.V)

# Side stream for overlapping independent kernels (see build_attention_inputs).
# Created lazily on first use, which happens in eager warmups, never inside
# graph capture.
_SIDE_STREAM: "torch.cuda.Stream | None" = None


def _side_stream() -> "torch.cuda.Stream":
    global _SIDE_STREAM
    if _SIDE_STREAM is None:
        _SIDE_STREAM = torch.cuda.Stream()
    return _SIDE_STREAM


@dataclass(frozen=True, slots=True)
class LoopFeatureFlags:
    """Dispatch switches; every custom op has a reference fallback."""

    use_custom_attnres_read: bool = False
    use_custom_cross_pass_read: bool = False
    use_custom_message_gate: bool = False
    use_custom_loop_qkv: bool = False
    use_packed_qkv_postprocess: bool = True


@dataclass(frozen=True, slots=True)
class LayerParams:
    """Weights needed to construct one layer's attention and MoE inputs."""

    attn_reader_query: torch.Tensor
    moe_reader_query: torch.Tensor
    shared_norm_weight: torch.Tensor
    qkv_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    stream_norm_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    post_attention_norm_weight: torch.Tensor
    # Q4_K blocks for q/k/v stacked along the output axis (q, k, v in
    # order): (qs, sc, mn, d, dmin) as GGUFLoader.q4k_matrix returns
    # them.  When present the T=1 postprocess streams these instead of
    # the bf16 qkv_weights.
    qkv_q4k: tuple[torch.Tensor, ...] | None = None
    v_rms_weight: torch.Tensor | None = None
    qk_clip_threshold: float = 100.0
    epsilon: float = 1e-6
    # Core layers only (passes 2-3):
    cross_pass_queries: torch.Tensor | None = None
    gate_weights: (
        dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None
    ) = None
    # Pre-stacked [Q,K,V] gate weights (down, forget, gain) for the grouped
    # gate kernels -- constant per layer, so they are built once instead
    # of re-stacked on every one of the 48 visits.
    gate_stacks: tuple[torch.Tensor, ...] | None = None


@dataclass(slots=True)
class AttentionInputs:
    visit: Visit
    current_sources: torch.Tensor
    current_mix: torch.Tensor
    # Post-norm per-stream Q/K/V projection inputs [T, 3, D] (the exact
    # inputs the real attention projections consume).
    input_qkv: torch.Tensor
    mixed_qkv: torch.Tensor
    inverse_rms: torch.Tensor
    packed_qkv: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    # Debug / gated-path intermediates (None on the pass-1 bypass path
    # where not applicable).
    normalised_current_sources: torch.Tensor | None = None
    current_scores: torch.Tensor | None = None
    current_weights: torch.Tensor | None = None
    # Full-attention layers (5/11/17/23): per-stream current mixes from
    # the three attn_res_query rows; None on sliding layers.
    stream_current_mixes: tuple[torch.Tensor, ...] | None = None
    stream_current_scores: tuple[torch.Tensor, ...] | None = None
    stream_current_weights: tuple[torch.Tensor, ...] | None = None
    normalised_prev_sources: torch.Tensor | None = None
    cross_scores: torch.Tensor | None = None
    cross_weights: torch.Tensor | None = None
    messages: torch.Tensor | None = None
    gate_debug: dict[str, tuple] | None = None


@dataclass(slots=True)
class MoeInputs:
    visit: Visit
    current_sources: torch.Tensor
    current_mix: torch.Tensor
    mixed_moe: torch.Tensor
    moe_input: torch.Tensor
    current_scores: torch.Tensor | None = None
    current_weights: torch.Tensor | None = None
    message_moe: torch.Tensor | None = None
    gate_debug: tuple | None = None


@dataclass(slots=True)
class VisitRecord:
    visit: Visit
    attention: AttentionInputs
    moe: MoeInputs


AttentionFn = Callable[[Visit, AttentionInputs], torch.Tensor]
MoeFn = Callable[[Visit, MoeInputs], torch.Tensor]


def _plain_inverse_rms(x: torch.Tensor, epsilon: float) -> torch.Tensor:
    x_fp32 = x.float()
    return torch.rsqrt(
        torch.mean(x_fp32 * x_fp32, dim=-1) + epsilon
    )


def _plain_normalised(sources: torch.Tensor, epsilon: float) -> torch.Tensor:
    sources_fp32 = sources.float()
    normalised = sources_fp32 * torch.rsqrt(
        torch.mean(sources_fp32 * sources_fp32, dim=-1, keepdim=True)
        + epsilon
    )
    return normalised.to(sources.dtype)


def _read_current(sources, query, params, flags, return_debug):
    use_kernel = flags.use_custom_attnres_read and sources.is_cuda
    if use_kernel:
        if return_debug:
            mixed, scores, weights = attnres_read(
                sources, query, epsilon=params.epsilon, return_debug=True
            )
            normalised = _plain_normalised(sources, params.epsilon)
            return normalised, scores, weights, mixed
        mixed = attnres_read(sources, query, epsilon=params.epsilon)
        return None, None, None, mixed
    normalised, scores, weights, mixed = attnres_read_reference(
        sources, query, epsilon=params.epsilon
    )
    if return_debug:
        return normalised, scores, weights, mixed
    return None, None, None, mixed


def _read_cross(b2, b3, queries, params, flags, return_debug):
    use_kernel = flags.use_custom_cross_pass_read and b2.is_cuda
    if use_kernel:
        if return_debug:
            messages, scores, weights = cross_pass_read(
                b2, b3, queries, epsilon=params.epsilon, return_debug=True
            )
            normalised = _plain_normalised(
                torch.stack((b2, b3), dim=1), params.epsilon
            )
            return normalised, scores, weights, messages
        return None, None, None, cross_pass_read(
            b2, b3, queries, epsilon=params.epsilon
        )
    normalised, scores, weights, messages = cross_pass_read_reference(
        b2, b3, queries, epsilon=params.epsilon
    )
    if return_debug:
        return normalised, scores, weights, messages
    return None, None, None, messages


def _apply_gate(x, m, gate_params, params, flags, return_debug):
    down_weight, forget_weight, gain_weight = gate_params
    use_kernel = flags.use_custom_message_gate and x.is_cuda
    if use_kernel:
        if return_debug:
            return message_gate(
                x,
                m,
                down_weight,
                forget_weight,
                gain_weight,
                epsilon=params.epsilon,
                return_debug=True,
            )
        return message_gate(
            x, m, down_weight, forget_weight, gain_weight,
            epsilon=params.epsilon,
        )
    reference = message_gate_reference(
        x, m, down_weight, forget_weight, gain_weight,
        epsilon=params.epsilon,
    )
    if return_debug:
        return reference
    return reference[7]


def _plain_postprocess(packed, params):
    num_tokens = packed.shape[0]
    q = packed[:, : CONTRACT.q_width].view(
        num_tokens, CONTRACT.num_query_heads, CONTRACT.head_dimension
    ).float()
    k = packed[
        :, CONTRACT.q_width : CONTRACT.q_width + CONTRACT.k_width
    ].view(
        num_tokens, CONTRACT.num_key_value_heads, CONTRACT.head_dimension
    ).float()
    v = packed[
        :, CONTRACT.q_width + CONTRACT.k_width :
    ].view(
        num_tokens, CONTRACT.num_key_value_heads, CONTRACT.head_dimension
    ).float()

    def clip(t):
        norms = torch.sqrt((t * t).sum(dim=-1, keepdim=True))
        scale = torch.clamp(
            params.qk_clip_threshold / norms.clamp_min(1e-6), max=1.0
        )
        return t * scale

    q = clip(q).to(packed.dtype)
    k = clip(k).to(packed.dtype)
    v = v * torch.rsqrt(
        (v * v).mean(dim=-1, keepdim=True) + params.epsilon
    )
    if params.v_rms_weight is not None:
        v = v * params.v_rms_weight.float()
    v = v.to(packed.dtype)
    return q, k, v


def _postprocess(packed, params, flags):
    if flags.use_packed_qkv_postprocess and packed.is_cuda:
        try:
            from fused_kernel.kernels.qkv_postprocess import (
                packed_qkv_postprocess,
            )
            from fused_kernel.kernels.qkv_projection import (
                INKLING_2_MINI_LAYOUT,
            )

            return packed_qkv_postprocess(
                packed,
                INKLING_2_MINI_LAYOUT,
                params.v_rms_weight,
                params.qk_clip_threshold,
            )
        except ImportError:
            # Baseline fused_kernel package not importable (this
            # checkout has no repo-root fused_kernel): plain fallback.
            # Kernel/runtime errors must propagate, not fall back.
            pass
    return _plain_postprocess(packed, params)


def build_layer_params(
    loader,
    layer_idx: int,
    msg_queries: torch.Tensor | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cuda",
) -> LayerParams:
    """Build one layer's executor params from a GGUF loader (residency).

    Q8_0 matrices are dequantized by the loader and cast to ``dtype``;
    F32 gate/query/norm tensors are cast likewise.  ``msg_queries`` is
    the stacked ``[12, 4, 2304]`` tensor from
    `reference.gguf_loader.load_core_msg_queries` (core layers only).
    """
    device = torch.device(device)

    def w(name, transpose=False):
        tensor = loader.tensor(f"blk.{layer_idx}.{name}.weight")
        if transpose:
            tensor = tensor.T
        return tensor.to(device=device, dtype=dtype).contiguous()

    def has(name):
        return loader.has(f"blk.{layer_idx}.{name}.weight")

    if has("attn_q_inp_norm"):
        stream_norms = tuple(w(f"attn_{kind}_inp_norm") for kind in ("q", "k", "v"))
        shared_norm = stream_norms[0]
    else:
        shared_norm = w("attn_norm")
        stream_norms = (shared_norm, shared_norm, shared_norm)

    attn_query = (
        w("attn_res_query")
        if has("attn_res_query")
        else torch.zeros(HIDDEN_SIZE, device=device, dtype=dtype)
    )

    gates = None
    gate_stacks = None
    cross_queries = None
    if CONTRACT.core_start <= layer_idx < CONTRACT.core_end:
        if msg_queries is None:
            raise ValueError(
                "core layer params require stacked msg_queries [12, 4, D]"
            )
        gates = {
            name: tuple(
                t.to(device=device, dtype=dtype).contiguous()
                for t in triple
            )
            for name, triple in load_gate_weights(loader, layer_idx).items()
        }
        gate_stacks = tuple(
            torch.stack([gates[s.name][i] for s in _QKV_STREAMS]).contiguous()
            for i in range(3)
        )
        local_idx = layer_idx - CONTRACT.core_start
        cross_queries = msg_queries[local_idx].to(
            device=device, dtype=dtype
        ).contiguous()

    eps = float(
        loader.metadata.get(
            "inkling2_loop.attention.layer_norm_rms_epsilon", 1e-6
        )
    )
    clip = float(
        loader.metadata.get("inkling2_loop.attention.qk_clip", 22.627416610717773)
    )

    qkv_q4k = None
    if all(
        loader.tensor_type_id(f"blk.{layer_idx}.attn_{kind}.weight") == 12
        for kind in ("q", "k", "v")
    ):
        parts = [
            loader.q4k_matrix(f"blk.{layer_idx}.attn_{kind}.weight")
            for kind in ("q", "k", "v")
        ]
        qkv_q4k = tuple(
            torch.cat([p[i] for p in parts], dim=0).to(device)
            for i in range(5)
        )
    return LayerParams(
        attn_reader_query=attn_query,
        moe_reader_query=w("ffn_res_query"),
        shared_norm_weight=shared_norm,
        qkv_weights=tuple(
            w(f"attn_{kind}", transpose=True) for kind in ("q", "k", "v")
        ),
        qkv_q4k=qkv_q4k,
        stream_norm_weights=stream_norms,
        post_attention_norm_weight=w("ffn_norm"),
        v_rms_weight=None,
        qk_clip_threshold=clip,
        epsilon=eps,
        cross_pass_queries=cross_queries,
        gate_weights=gates,
        gate_stacks=gate_stacks,
    )


def build_all_layer_params(
    loader,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cuda",
) -> dict[int, LayerParams]:
    """Real-weight params for all 24 physical layers (lazy per tensor)."""
    from reference.gguf_loader import load_core_msg_queries

    msg_queries = load_core_msg_queries(loader)
    return {
        layer_idx: build_layer_params(
            loader, layer_idx, msg_queries, dtype=dtype, device=device
        )
        for layer_idx in range(CONTRACT.num_physical_layers)
    }


def build_attention_inputs(
    bank: LoopStateBank,
    layer_idx: int,
    pass_idx: int,
    params: LayerParams,
    flags: LoopFeatureFlags | None = None,
    *,
    return_debug: bool = False,
) -> AttentionInputs:
    """Construct one visit's attention inputs from the current bank state."""
    flags = flags or LoopFeatureFlags()
    validate_pass_for_layer(layer_idx, pass_idx)
    visit = make_visit(layer_idx, pass_idx)

    sources = bank.visible_sources(layer_idx)

    # The cross-pass read is independent of the current-mix read: launch it
    # on a side stream and join before its results are used.  Under graph
    # capture this becomes a fork/join pair (capture mode is global).
    gated = pass_idx > 0
    cross_pending = None
    side = None
    if gated and sources.is_cuda:
        if params.cross_pass_queries is None or params.gate_weights is None:
            raise ValueError(
                "core passes 2-3 require cross_pass_queries and gate_weights"
            )
        previous = bank.previous_messages
        if previous is None:
            raise RuntimeError(
                "core pass > 0 requires a frozen previous-pass bank"
            )
        side = _side_stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            cross_pending = _read_cross(
                previous.b2,
                previous.b3,
                params.cross_pass_queries,
                params,
                flags,
                return_debug,
            )

    # Real-model reads (llama.cpp/splash): layer 0 has no attention mix
    # (its input is the normed embedding itself); full-attention layers
    # carry three query rows, one current mix per Q/K/V stream; sliding
    # layers share one mix.
    stream_inputs: list[torch.Tensor]
    stream_scores = None
    stream_weights = None
    if layer_idx == 0:
        normalised_cur = cur_scores = cur_weights = None
        current_mix = sources[:, 0]
        stream_inputs = [current_mix, current_mix, current_mix]
    elif params.attn_reader_query.ndim == 2:
        if params.attn_reader_query.shape != (3, HIDDEN_SIZE):
            raise ValueError(
                "full-attention attn_reader_query must have shape "
                f"[3, {HIDDEN_SIZE}], received "
                f"{tuple(params.attn_reader_query.shape)}"
            )
        per_stream = [
            _read_current(
                sources,
                params.attn_reader_query[stream_idx],
                params,
                flags,
                return_debug,
            )
            for stream_idx in range(3)
        ]
        normalised_cur = per_stream[0][0]
        cur_scores = per_stream[0][1]
        cur_weights = per_stream[0][2]
        stream_inputs = [entry[3] for entry in per_stream]
        current_mix = stream_inputs[0]
        if return_debug:
            stream_scores = tuple(entry[1] for entry in per_stream)
            stream_weights = tuple(entry[2] for entry in per_stream)
    else:
        normalised_cur, cur_scores, cur_weights, current_mix = (
            _read_current(
                sources, params.attn_reader_query, params, flags, return_debug
            )
        )
        stream_inputs = [current_mix, current_mix, current_mix]

    messages = None
    normalised_prev = cross_scores = cross_weights = None
    gate_debug = None

    if gated:
        if cross_pending is not None:
            torch.cuda.current_stream().wait_stream(side)
            (
                normalised_prev,
                cross_scores,
                cross_weights,
                messages,
            ) = cross_pending
        else:
            if (
                params.cross_pass_queries is None
                or params.gate_weights is None
            ):
                raise ValueError(
                    "core passes 2-3 require cross_pass_queries and "
                    "gate_weights"
                )
            previous = bank.previous_messages
            if previous is None:
                raise RuntimeError(
                    "core pass > 0 requires a frozen previous-pass bank"
                )
            (
                normalised_prev,
                cross_scores,
                cross_weights,
                messages,
            ) = _read_cross(
                previous.b2,
                previous.b3,
                params.cross_pass_queries,
                params,
                flags,
                return_debug,
            )

        # Measured dispatch: grouped kernels win at T<=256 on a shared
        # (sliding-layer) current mix; full layers keep per-stream gates.
        use_grouped_gates = (
            flags.use_custom_message_gate
            and not return_debug
            and current_mix.is_cuda
            and current_mix.shape[0] <= 256
            and stream_inputs[0] is stream_inputs[1]
            and stream_inputs[1] is stream_inputs[2]
        )
        if use_grouped_gates:
            if params.gate_stacks is not None:
                down_stack, forget_stack, gain_stack = params.gate_stacks
            else:
                down_stack = torch.stack(
                    [params.gate_weights[s.name][0] for s in _QKV_STREAMS]
                ).contiguous()
                forget_stack = torch.stack(
                    [params.gate_weights[s.name][1] for s in _QKV_STREAMS]
                ).contiguous()
                gain_stack = torch.stack(
                    [params.gate_weights[s.name][2] for s in _QKV_STREAMS]
                ).contiguous()
            if stream_inputs[0].shape[0] <= 128:
                # Fused cross+gate kernel (one launch; messages still
                # computed above for AttentionInputs/MoE stream):
                # 1.73x vs grouped gate stage @T=1, even @T=128.
                mixed_qkv = fused_cross_gate_mixed(
                    stream_inputs[0],
                    previous.b2,
                    previous.b3,
                    params.cross_pass_queries,
                    down_stack,
                    forget_stack,
                    gain_stack,
                    epsilon=params.epsilon,
                )
            else:
                mixed_qkv = grouped_three_gate_qkv(
                    stream_inputs[0],
                    messages[:, :3].contiguous(),
                    down_stack,
                    forget_stack,
                    gain_stack,
                    epsilon=params.epsilon,
                )
        else:
            mixed_streams = []
            gate_debug = {} if return_debug else None
            for stream in _QKV_STREAMS:
                gate_out = _apply_gate(
                    stream_inputs[int(stream)],
                    messages[:, int(stream)],
                    params.gate_weights[stream.name],
                    params,
                    flags,
                    return_debug,
                )
                if return_debug:
                    gate_debug[stream.name] = gate_out
                    mixed_streams.append(gate_out[7])
                else:
                    mixed_streams.append(gate_out)
            mixed_qkv = torch.stack(mixed_streams, dim=1)
        norm_weights = params.stream_norm_weights
    else:
        # Pass-1 bypass: no gates/messages.  Sliding layers share one mix
        # and the shared norm weight; full layers already have per-stream
        # mixes and use their stream-specific input norms.
        mixed_qkv = torch.stack(stream_inputs, dim=1)
        if params.attn_reader_query.ndim == 2 and layer_idx != 0:
            norm_weights = params.stream_norm_weights
        else:
            norm_weights = (
                params.shared_norm_weight,
                params.shared_norm_weight,
                params.shared_norm_weight,
            )

    if flags.use_custom_loop_qkv and mixed_qkv.is_cuda:
        # Fused single launch: inverse RMS + weighted norm-apply
        # (replaces the inverse-RMS kernel plus ~9 torch ops).
        inverse_rms, input_qkv = qkv_stream_norm_apply(
            mixed_qkv, norm_weights, epsilon=params.epsilon
        )
    else:
        inverse_rms = torch.stack(
            [
                _plain_inverse_rms(
                    mixed_qkv[:, s], params.epsilon
                )
                for s in range(mixed_qkv.shape[1])
            ],
            dim=1,
        )
        input_qkv = torch.stack(
            [
                (
                    mixed_qkv[:, s].float()
                    * inverse_rms[:, s][:, None]
                    * norm_weights[s].float()[None, :]
                ).to(mixed_qkv.dtype)
                for s in range(3)
            ],
            dim=1,
        )

    weight_q, weight_k, weight_v = params.qkv_weights
    qkv_args = (
        mixed_qkv[:, 0],
        mixed_qkv[:, 1],
        mixed_qkv[:, 2],
        inverse_rms[:, 0],
        inverse_rms[:, 1],
        inverse_rms[:, 2],
        norm_weights[0],
        norm_weights[1],
        norm_weights[2],
        weight_q,
        weight_k,
        weight_v,
    )
    # Measured dispatch: the blocked-GEMM fused projection+postprocess
    # kernel (v2) beats GEMM+baseline postprocess at every measured T
    # (3.3x @T=1, 4.4x @T=16, 3.3x @T=128, 1.6x @T=512 eager), so it is
    # unconditional in kernel mode.  (The earlier per-head v1 kernel
    # lost at T>=128 and was threshold-restricted; v2 replaces it.)
    # In fused mode packed_qkv holds the *post-processed* concatenation.
    use_fused_qkv = (
        flags.use_custom_loop_qkv
        and mixed_qkv.is_cuda
        and not return_debug
    )
    if use_fused_qkv:
        m1 = None
        if mixed_qkv.shape[0] == 1 and params.qkv_q4k is None:
            m1 = qkv_m1_cuda(
                mixed_qkv,
                inverse_rms,
                norm_weights,
                weight_q,
                weight_k,
                weight_v,
                params.v_rms_weight,
                params.qk_clip_threshold,
                params.epsilon,
            )
        if m1 is not None:
            # One CUDA kernel (split-K) for norm + projection +
            # postprocess; measured 2.7x the Triton chain at T=1.
            q, k, v = (t.unsqueeze(0) for t in m1)
            packed_qkv = torch.cat(
                [
                    q.reshape(mixed_qkv.shape[0], -1),
                    k.reshape(mixed_qkv.shape[0], -1),
                    v.reshape(mixed_qkv.shape[0], -1),
                ],
                dim=1,
            )
        else:
            # Write Q/K/V straight into one packed buffer: the kernel
            # stores through strided views, so the per-visit cat (and its
            # three temporaries) disappears.
            num_tokens = mixed_qkv.shape[0]
            packed_qkv = torch.empty(
                (
                    num_tokens,
                    CONTRACT.q_width + CONTRACT.k_width + CONTRACT.v_width,
                ),
                device=mixed_qkv.device,
                dtype=mixed_qkv.dtype,
            )
            packed_width = packed_qkv.shape[1]
            q = packed_qkv.as_strided(
                (num_tokens, CONTRACT.num_query_heads, CONTRACT.head_dimension),
                (packed_width, CONTRACT.head_dimension, 1),
                0,
            )
            k = packed_qkv.as_strided(
                (
                    num_tokens,
                    CONTRACT.num_key_value_heads,
                    CONTRACT.head_dimension,
                ),
                (packed_width, CONTRACT.head_dimension, 1),
                CONTRACT.q_width,
            )
            v = packed_qkv.as_strided(
                (
                    num_tokens,
                    CONTRACT.num_key_value_heads,
                    CONTRACT.head_dimension,
                ),
                (packed_width, CONTRACT.head_dimension, 1),
                CONTRACT.q_width + CONTRACT.k_width,
            )
            fused_qkv_projection_postprocess(
                mixed_qkv,
                inverse_rms,
                norm_weights[0],
                norm_weights[1],
                norm_weights[2],
                weight_q,
                weight_k,
                weight_v,
                params.v_rms_weight,
                clip_threshold=params.qk_clip_threshold,
                epsilon=params.epsilon,
                qkv_q4k=params.qkv_q4k,
                q_out=q,
                k_out=k,
                v_out=v,
            )
    else:
        if flags.use_custom_loop_qkv and mixed_qkv.is_cuda:
            packed_qkv = loop_qkv_projection(*qkv_args)
        else:
            packed_qkv = loop_qkv_projection_reference(*qkv_args)
        q, k, v = _postprocess(packed_qkv, params, flags)
        # Match fused-mode semantics: packed_qkv is the post-processed
        # concatenation (raw projection was only an intermediate here).
        packed_qkv = torch.cat(
            [
                q.reshape(mixed_qkv.shape[0], -1),
                k.reshape(mixed_qkv.shape[0], -1),
                v.reshape(mixed_qkv.shape[0], -1),
            ],
            dim=1,
        )

    return AttentionInputs(
        visit=visit,
        current_sources=sources,
        current_mix=current_mix,
        input_qkv=input_qkv,
        mixed_qkv=mixed_qkv,
        inverse_rms=inverse_rms,
        packed_qkv=packed_qkv,
        q=q,
        k=k,
        v=v,
        normalised_current_sources=normalised_cur,
        current_scores=cur_scores,
        current_weights=cur_weights,
        stream_current_mixes=(
            tuple(stream_inputs)
            if params.attn_reader_query.ndim == 2 and layer_idx != 0
            else None
        ),
        stream_current_scores=stream_scores,
        stream_current_weights=stream_weights,
        normalised_prev_sources=normalised_prev,
        cross_scores=cross_scores,
        cross_weights=cross_weights,
        messages=messages,
        gate_debug=gate_debug,
    )


def build_moe_inputs(
    bank: LoopStateBank,
    layer_idx: int,
    pass_idx: int,
    params: LayerParams,
    attention_inputs: AttentionInputs,
    flags: LoopFeatureFlags | None = None,
    *,
    return_debug: bool = False,
) -> MoeInputs:
    """Construct the MoE input *after* the attention output update.

    The bank must already contain this layer's attention output in the
    active sum.  Passes 2-3 route ``message_moe`` through the MoE gate;
    pass 1 applies only the weighted post-attention RMSNorm.
    """
    flags = flags or LoopFeatureFlags()
    validate_pass_for_layer(layer_idx, pass_idx)
    visit = make_visit(layer_idx, pass_idx)

    sources = bank.visible_sources(layer_idx)
    normalised_cur, cur_scores, cur_weights, current_mix = _read_current(
        sources, params.moe_reader_query, params, flags, return_debug
    )

    message_moe = None
    gate_debug = None
    if pass_idx > 0:
        if params.gate_weights is None:
            raise ValueError("core passes 2-3 require gate_weights")
        if attention_inputs.messages is None:
            raise ValueError(
                "gated MoE input requires attention_inputs.messages"
            )
        message_moe = attention_inputs.messages[:, int(CrossPassStream.MOE)]
        gate_out = _apply_gate(
            current_mix,
            message_moe,
            params.gate_weights[CrossPassStream.MOE.name],
            params,
            flags,
            return_debug,
        )
        if return_debug:
            gate_debug = gate_out
            mixed_moe = gate_out[7]
        else:
            mixed_moe = gate_out
    else:
        mixed_moe = current_mix

    if (
        flags.use_custom_loop_qkv
        and mixed_moe.is_cuda
        and not return_debug
    ):
        _, normed_moe = qkv_stream_norm_apply(
            mixed_moe.unsqueeze(1),
            [params.post_attention_norm_weight],
            epsilon=params.epsilon,
        )
        moe_input = normed_moe[:, 0]
    else:
        moe_input = (
            mixed_moe.float()
            * torch.rsqrt(
                torch.mean(mixed_moe.float() ** 2, dim=-1, keepdim=True)
                + params.epsilon
            )
            * params.post_attention_norm_weight.float()
        ).to(mixed_moe.dtype)

    return MoeInputs(
        visit=visit,
        current_sources=sources,
        current_mix=current_mix,
        mixed_moe=mixed_moe,
        moe_input=moe_input,
        current_scores=cur_scores,
        current_weights=cur_weights,
        message_moe=message_moe,
        gate_debug=gate_debug,
    )


class LoopExecutor:
    """Drive the 48-visit schedule over a :class:`LoopStateBank`.

    Attention and MoE computation are injected callables; the executor
    owns scheduling, state transitions and input construction.
    """

    def __init__(
        self,
        params_by_layer: dict[int, LayerParams],
        attention_fn: AttentionFn,
        moe_fn: MoeFn,
        flags: LoopFeatureFlags | None = None,
        on_visit: Callable[[VisitRecord], None] | None = None,
    ) -> None:
        self._params = dict(params_by_layer)
        self._attention_fn = attention_fn
        self._moe_fn = moe_fn
        self._flags = flags or LoopFeatureFlags()
        self._on_visit = on_visit

    def _run_visit(
        self,
        bank,
        layer_idx: int,
        pass_idx: int,
        records: list[VisitRecord],
        retain_records: bool = True,
    ) -> None:
        params = self._params[layer_idx]
        visit = make_visit(layer_idx, pass_idx)

        attention_inputs = build_attention_inputs(
            bank, layer_idx, pass_idx, params, self._flags
        )
        attention_output = self._attention_fn(visit, attention_inputs)
        bank.update_active_sum(attention_output, layer_idx=layer_idx)

        moe_inputs = build_moe_inputs(
            bank,
            layer_idx,
            pass_idx,
            params,
            attention_inputs,
            self._flags,
        )
        moe_output = self._moe_fn(visit, moe_inputs)
        bank.update_active_sum(moe_output, layer_idx=layer_idx)

        record = VisitRecord(
            visit=visit,
            attention=attention_inputs,
            moe=moe_inputs,
        )
        if retain_records:
            records.append(record)
        if self._on_visit is not None:
            self._on_visit(record)

    def run_full_schedule(
        self,
        v0: torch.Tensor,
        *,
        use_static_bank: bool = False,
        retain_records: bool = True,
    ) -> tuple[list[VisitRecord], LoopStateBank]:
        """Run prelude + three core passes + coda (48 visits).

        With ``use_static_bank=True`` the schedule runs over a
        :class:`StaticLoopStateBank` sharing the caller's ``v0`` tensor
        (graph-capturable; see loop/graph_capture.py).  With
        ``retain_records=False`` visit records are streamed to the
        ``on_visit`` callback instead of accumulated (decode mode).
        """
        records: list[VisitRecord] = []
        if use_static_bank:
            bank: LoopStateBank | StaticLoopStateBank = (
                StaticLoopStateBank(v0)
            )
        else:
            bank = LoopStateBank(v0)

        for layer_idx in range(0, CORE_START):
            self._run_visit(bank, layer_idx, 0, records, retain_records)
        bank.complete_active_block()  # B1 completed

        if use_static_bank:
            assert isinstance(bank, StaticLoopStateBank)
            bank.begin_core_pass()
        else:
            # Enter core pass 1 as a core-pass bank (pass_idx=0) reusing
            # the prelude's v0 and completed B1.
            bank = LoopStateBank.start_core_pass(
                bank.v0, bank.completed_blocks[0], pass_idx=0
            )

        for pass_idx in range(NUM_PASSES):
            for layer_idx in range(CORE_START, CORE_END):
                self._run_visit(
                    bank, layer_idx, pass_idx, records, retain_records
                )
                if layer_idx == CORE_START + 5:
                    bank.complete_b2()
                if layer_idx == CORE_END - 1:
                    bank.complete_b3()
            if pass_idx < NUM_PASSES - 1:
                bank = bank.start_next_core_pass()

        for layer_idx in range(CORE_END, CONTRACT.num_physical_layers):
            self._run_visit(bank, layer_idx, 0, records, retain_records)
        bank.complete_active_block()  # B4 completed

        return records, bank


__all__ = [
    "AttentionFn",
    "AttentionInputs",
    "LayerParams",
    "LoopExecutor",
    "LoopFeatureFlags",
    "MoeFn",
    "MoeInputs",
    "VisitRecord",
    "build_attention_inputs",
    "build_moe_inputs",
]
