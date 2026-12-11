"""PyTorch (FP32) decode reference port of Inkling 2 Mini.

Implements the model equations from the authoritative sources
(llama.cpp `inkling2.cpp`/`inkling2-loop.cpp`, the splash project's
executable NumPy reference, and the gufo FORWARD.md tensor mapping)
against GGUF tensors loaded by `reference/gguf_loader.py`:

* token embedding + weighted RMSNorm;
* 48 applications per token (prelude, 3 core passes, coda), each with
  its own KV cache slot and short-conv histories;
* block AttnRes mixes (layer 0: none; full layers 5/11/17/23: three
  queries), cross-pass messages from the previous pass's B2/B3 states,
  rank-64 message gates;
* attention: Q/K/V/relative/sink/gate projections, short convolutions
  (dynamic taps on full layers), per-head scales + L2 clips, relative
  bias table, sink-logit softmax, sigmoid output gate, output proj +
  post conv;
* MoE: sigmoid router + selection bias (top-8), SITU experts, post conv;
* final block mix, output norm, lm_head over the real vocabulary,
  softcap 30.

Decode is one token at a time with explicit caches; prefill is the same
loop over tokens (correct, not optimized).  FP32 throughout -- the
bf16 rounding points of the original model are a later refinement
(splash `--rows bf16` documents them).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from loop.contract import CONTRACT
from reference.gguf_loader import GGUFLoader

CLIP_EPSILON = 1e-6
ROUTING_EPSILON = 1e-20


@dataclass(frozen=True, slots=True)
class ModelLayout:
    layers: int
    hidden: int
    vocabulary: int
    heads: int
    kv_heads: int
    head_dim: int
    experts: int
    experts_per_token: int
    expert_intermediate: int
    window: int
    sliding: tuple[bool, ...]
    relative_length: int
    qk_clip: float
    relative_clip: float
    log_scale_floor: int
    log_scale_alpha: float
    conv_taps: int
    block_size: int
    loop_start: int
    loop_end: int
    passes: int
    gate_rank: int
    gate_softcap: float
    up_softcap: float
    route_scale: float
    logit_softcap: float
    norm_eps: float

    def schedule(self) -> list[tuple[int, int]]:
        loop = [
            (layer, index)
            for index in range(self.passes)
            for layer in range(self.loop_start, self.loop_end)
        ]
        return (
            [(layer, 0) for layer in range(self.loop_start)]
            + loop
            + [(layer, 0) for layer in range(self.loop_end, self.layers)]
        )


def _unweighted_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(
        torch.mean(x * x, dim=-1, keepdim=True) + eps
    )


def _rms_norm(x, weight, eps):
    return _unweighted_norm(x, eps) * weight


def _l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    scale = torch.clamp(threshold / (norms + CLIP_EPSILON), max=1.0)
    return x * scale


def _block_mix(states, current, queries, eps=1e-6):
    """Softmax mix over [states..., current] normed, per query row."""
    normed = _unweighted_norm(
        torch.stack([*states, current], dim=0), eps
    )
    scores = normed @ queries.T / math.sqrt(current.shape[-1])
    weights = torch.softmax(scores, dim=0)
    return weights.T @ normed


def _message_gate(x, message, down, forget, gain, eps):
    joined = torch.cat(
        (_unweighted_norm(x, eps), _unweighted_norm(message, eps)), dim=-1
    )
    gate = down @ joined
    return (1.0 - torch.tanh(forget @ gate)) * x + torch.tanh(
        gain @ gate
    ) * message


class InklingModelReference:
    """Single-sequence decode port over a GGUFLoader."""

    def __init__(self, loader: GGUFLoader, device="cpu"):
        self._loader = loader
        self._device = torch.device(device)
        self.layout = self._read_layout()
        self._device_cache: dict[str, torch.Tensor] = {}
        self.reset()

    # -- layout / weights ------------------------------------------------
    def _read_layout(self) -> ModelLayout:
        meta = self._loader.metadata

        def key(name, default=None):
            full = f"inkling2_loop.{name}"
            if full not in meta:
                if default is None:
                    raise ValueError(f"GGUF lacks {full}")
                return default
            return meta[full]

        if meta.get("general.architecture") != "inkling2_loop":
            raise ValueError(
                f"expected inkling2_loop GGUF, got "
                f"{meta.get('general.architecture')!r}"
            )
        heads = key("attention.head_count")
        kv_heads = key("attention.head_count_kv")
        return ModelLayout(
            layers=int(key("block_count")),
            hidden=int(key("embedding_length")),
            vocabulary=int(key("vocab_size_unpadded")),
            heads=int(heads[0]),
            kv_heads=int(kv_heads[0]),
            head_dim=int(key("attention.key_length")),
            experts=int(key("expert_count")),
            experts_per_token=int(key("expert_used_count")),
            expert_intermediate=int(key("expert_feed_forward_length")),
            window=int(key("attention.sliding_window")),
            sliding=tuple(
                bool(v) for v in key("attention.sliding_window_pattern")
            ),
            relative_length=int(key("attention.relative_length")),
            qk_clip=float(key("attention.qk_clip")),
            relative_clip=float(key("attention.relative_clip")),
            log_scale_floor=int(key("attention.log_scale_floor")),
            log_scale_alpha=float(key("attention.log_scale_alpha")),
            conv_taps=int(key("shortconv.l_cache", 4)),
            block_size=int(key("attn_res.block_size")),
            loop_start=int(key("loop.start")),
            loop_end=int(key("loop.end")),
            passes=int(key("loop.count")),
            gate_rank=int(key("loop.gate_rank")),
            gate_softcap=float(key("activation.situ_beta")),
            up_softcap=float(key("activation.situ_linear_beta")),
            route_scale=float(key("expert_weights_scale")),
            logit_softcap=float(key("final_logit_softcapping")),
            norm_eps=float(key("attention.layer_norm_rms_epsilon")),
        )

    def reset(self) -> None:
        self._position = 0
        # slot -> (positions [S], keys [kv,S,dim], values [kv,S,dim])
        self._kv: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._conv_hist: dict[tuple[int, str], torch.Tensor] = {}

    def _weight(self, name: str) -> torch.Tensor:
        cached = self._device_cache.get(name)
        if cached is None:
            cached = self._loader.tensor(name).to(
                device=self._device, dtype=torch.float32
            )
            self._device_cache[name] = cached
        return cached

    def _layer_weight(self, layer: int, name: str) -> torch.Tensor:
        return self._weight(f"blk.{layer}.{name}.weight")

    def _has(self, layer: int, name: str) -> bool:
        return self._loader.has(f"blk.{layer}.{name}.weight")

    def _expert_weight(self, layer: int, name: str, expert: int) -> torch.Tensor:
        matrix = self._loader.tensor_outer_slice(
            f"blk.{layer}.{name}.weight", expert, expert + 1
        )[0].to(device=self._device, dtype=torch.float32)
        scale_name = f"blk.{layer}.{name}.scale"
        if self._loader.has(scale_name):
            scale = self._loader.tensor(scale_name).to(
                device=self._device, dtype=torch.float32
            )
            matrix = matrix * scale[expert]
        return matrix

    # -- primitives --------------------------------------------------------
    def _short_conv(self, slot, name, x, taps, dynamic=None):
        width = taps.shape[-1]
        key = (slot, name)
        history = self._conv_hist.get(key)
        if history is None:
            history = torch.zeros(
                (width - 1, x.shape[-1]),
                device=x.device,
                dtype=torch.float32,
            )
        window = torch.cat((history, x.unsqueeze(0)), dim=0)
        out = torch.zeros_like(x)
        channels = x.shape[-1]
        for lag in range(width):
            tap = taps[:, width - 1 - lag]
            if dynamic is not None:
                group = channels // dynamic.shape[0]
                tap = tap + dynamic[:, lag].repeat_interleave(group)
            out = out + tap * window[width - 1 - lag]
        terms = 2 * width + 1 if dynamic is not None else width + 1
        self._conv_hist[key] = window[1:]
        return (out + x) / math.sqrt(terms)

    def _moe(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        layout = self.layout
        router = self._layer_weight(layer, "ffn_gate_inp")
        bias = self._weight(f"blk.{layer}.exp_probs_b.bias")
        scores = torch.sigmoid(router @ x)
        chosen = torch.topk(scores + bias, layout.experts_per_token).indices
        chosen_scores = scores[chosen]
        weights = chosen_scores / (
            chosen_scores.sum() + ROUTING_EPSILON
        ) * layout.route_scale

        out = torch.zeros_like(x)
        for expert_idx, weight in zip(chosen.tolist(), weights.tolist()):
            gate_up = self._expert_weight(
                layer, "ffn_gate_up_exps", expert_idx
            )
            down = self._expert_weight(layer, "ffn_down_exps", expert_idx)
            gate, up = torch.split(gate_up @ x, layout.expert_intermediate)
            activation = (
                torch.tanh(gate / layout.gate_softcap) * layout.gate_softcap
                * torch.sigmoid(gate)
                * torch.tanh(up / layout.up_softcap) * layout.up_softcap
            )
            out = out + weight * (down @ activation)
        return out

    # -- one application ---------------------------------------------------
    def _application(self, slot, layer, hidden, stack, messages):
        layout = self.layout
        eps = layout.norm_eps
        sliding = layout.sliding[layer]
        heads, kv_heads, dim = (
            layout.heads,
            layout.kv_heads,
            layout.head_dim,
        )
        position = self._position

        # Attention inputs.
        if layer == 0 or not self._has(layer, "attn_res_query"):
            inputs = [hidden, hidden, hidden]
        else:
            queries = self._layer_weight(layer, "attn_res_query").reshape(
                -1, layout.hidden
            )
            mixed = _block_mix(stack, hidden, queries, eps)
            if sliding:
                inputs = [mixed[0], mixed[0], mixed[0]]
            else:
                inputs = [mixed[0], mixed[1], mixed[2]]

        if messages is not None:
            for j, kind in enumerate(("q", "k", "v")):
                inputs[j] = _message_gate(
                    inputs[j],
                    messages[j],
                    self._layer_weight(layer, f"loop_{kind}_ctrl_down"),
                    self._layer_weight(layer, f"loop_{kind}_ctrl_forget"),
                    self._layer_weight(layer, f"loop_{kind}_ctrl_gain"),
                    eps,
                )

        if sliding:
            norm_w = self._layer_weight(layer, "attn_norm")
            inputs = [_rms_norm(x, norm_w, eps) for x in inputs]
        else:
            inputs = [
                _rms_norm(x, self._layer_weight(layer, f"attn_{kind}_inp_norm"), eps)
                for x, kind in zip(inputs, ("q", "k", "v"))
            ]
        q_in, k_in, v_in = inputs

        tau = 1.0
        if not sliding:
            tau = 1.0 + layout.log_scale_alpha * math.log(
                max((position + 1) / layout.log_scale_floor, 1.0)
            )

        q = (self._layer_weight(layer, "attn_q") @ q_in).view(heads, dim)
        q = _l2_clip(q * self._layer_weight(layer, "attn_q_clip"), layout.qk_clip)
        q = q * tau

        rel = (self._layer_weight(layer, "attn_rel") @ q_in).view(
            heads, layout.relative_length
        )
        rel = _l2_clip(
            rel * self._layer_weight(layer, "attn_rel_clip"),
            layout.relative_clip,
        )
        rel = rel * tau

        sink = self._layer_weight(layer, "attn_sink_proj") @ q_in
        gate = self._layer_weight(layer, "attn_gate") @ q_in

        convolved = []
        for x_in, kind in ((k_in, "k"), (v_in, "v")):
            projected = self._layer_weight(layer, f"attn_{kind}") @ x_in
            dynamic = None
            if not sliding:
                dynamic = (
                    self._layer_weight(layer, f"attn_{kind}_conv_proj") @ x_in
                ).view(kv_heads, layout.conv_taps)
            conv_out = self._short_conv(
                slot,
                kind,
                projected,
                self._layer_weight(layer, f"attn_{kind}_conv"),
                dynamic,
            )
            convolved.append(conv_out.view(kv_heads, dim))
        k = _l2_clip(convolved[0], layout.qk_clip)
        v = _unweighted_norm(convolved[1], eps)

        # Append to this slot's cache; trim sliding caches to the window.
        if slot in self._kv:
            positions, keys, values = self._kv[slot]
            positions = torch.cat(
                (positions, torch.tensor([position], device=self._device))
            )
            keys = torch.cat((keys, k.unsqueeze(1)), dim=1)
            values = torch.cat((values, v.unsqueeze(1)), dim=1)
        else:
            positions = torch.tensor([position], device=self._device)
            keys = k.unsqueeze(1)
            values = v.unsqueeze(1)
        if sliding and keys.shape[1] > layout.window:
            positions = positions[-layout.window :]
            keys = keys[:, -layout.window :, :]
            values = values[:, -layout.window :, :]
        self._kv[slot] = (positions, keys, values)

        # Scores with relative bias + sink softmax.
        group = heads // kv_heads
        keys_expanded = keys.repeat_interleave(group, dim=0)
        values_expanded = values.repeat_interleave(group, dim=0)
        scores = torch.einsum("hd,hsd->hs", q, keys_expanded) / math.sqrt(dim)
        table = self._layer_weight(layer, "attn_rel_bias")  # [extent, rel_len]
        distances = position - positions
        extent = table.shape[0]
        bias_index = distances.clamp(0, extent - 1)
        bias = torch.einsum("hd,sd->hs", rel, table[bias_index])
        bias = torch.where(
            (distances < extent).unsqueeze(0), bias, torch.zeros_like(bias)
        )
        scores = scores + bias
        peak = torch.maximum(scores.amax(dim=-1), sink)
        exp_scores = torch.exp(scores - peak.unsqueeze(-1))
        denom = exp_scores.sum(dim=-1) + torch.exp(sink - peak)
        probs = exp_scores / denom.unsqueeze(-1)
        context = torch.einsum("hs,hsd->hd", probs, values_expanded)

        gated = context.reshape(heads * dim) * torch.sigmoid(gate)
        attn_projected = self._layer_weight(layer, "attn_output") @ gated
        attn_out = self._short_conv(
            slot,
            "attn",
            attn_projected,
            self._layer_weight(layer, "attn_post_conv"),
        )

        if layer % layout.block_size == 0:
            stack = [*stack, hidden]
            residual = attn_out
        else:
            residual = hidden + attn_out

        # FFN input mix + optional MoE gate.
        ffn_mix = _block_mix(
            stack,
            residual,
            self._layer_weight(layer, "ffn_res_query").reshape(1, -1),
            eps,
        )[0]
        if messages is not None:
            ffn_mix = _message_gate(
                ffn_mix,
                messages[3],
                self._layer_weight(layer, "loop_ffn_ctrl_down"),
                self._layer_weight(layer, "loop_ffn_ctrl_forget"),
                self._layer_weight(layer, "loop_ffn_ctrl_gain"),
                eps,
            )
        normed = _rms_norm(
            ffn_mix, self._layer_weight(layer, "ffn_norm"), eps
        )
        moe_out = self._moe(layer, normed)
        ffn_out = self._short_conv(
            slot,
            "ffn",
            moe_out,
            self._layer_weight(layer, "ffn_post_conv"),
        )
        return residual + ffn_out, stack

    # -- decode ------------------------------------------------------------
    def decode_token(self, token_id: int) -> torch.Tensor:
        """One decode step; returns softcapped logits [vocab_unpadded]."""
        layout = self.layout
        eps = layout.norm_eps

        emb_row = self._loader.tensor_outer_slice(
            "token_embd.weight", token_id, token_id + 1
        )[0].to(device=self._device, dtype=torch.float32)
        hidden = _rms_norm(
            emb_row, self._weight("token_embd_norm.weight"), eps
        )
        stack: list[torch.Tensor] = []
        slot = 0

        for layer in range(layout.loop_start):
            hidden, stack = self._application(
                slot, layer, hidden, stack, None
            )
            slot += 1

        prelude_hidden, prelude_stack = hidden, list(stack)
        for pass_idx in range(layout.passes):
            if pass_idx > 0:
                bank_states = stack[len(prelude_stack) + 1 :]
                bank_out = hidden
                hidden, stack = prelude_hidden, list(prelude_stack)
            for layer in range(layout.loop_start, layout.loop_end):
                messages = None
                if pass_idx > 0:
                    msg_query = self._layer_weight(
                        layer, "loop_msg_query"
                    ).reshape(4, layout.hidden)
                    messages = _block_mix(
                        bank_states, bank_out, msg_query, eps
                    )
                hidden, stack = self._application(
                    slot, layer, hidden, stack, messages
                )
                slot += 1

        for layer in range(layout.loop_end, layout.layers):
            hidden, stack = self._application(
                slot, layer, hidden, stack, None
            )
            slot += 1

        final = _block_mix(
            stack,
            hidden,
            self._weight("output_res_query.weight").reshape(1, -1),
            eps,
        )[0]
        normed = _rms_norm(
            final, self._weight("output_norm.weight"), eps
        )

        logits = torch.empty(
            layout.vocabulary, device=self._device, dtype=torch.float32
        )
        chunk = 16384
        for start in range(0, layout.vocabulary, chunk):
            stop = min(start + chunk, layout.vocabulary)
            rows = self._loader.tensor_outer_slice(
                "output.weight", start, stop
            ).to(device=self._device, dtype=torch.float32)
            logits[start:stop] = rows @ normed
        logits = torch.tanh(logits / layout.logit_softcap) * layout.logit_softcap

        self._position += 1
        return logits

    def forward_tokens(self, token_ids) -> torch.Tensor:
        """Decode a token sequence (decode-style, exact causal)."""
        return torch.stack(
            [self.decode_token(int(t)) for t in token_ids], dim=0
        )


__all__ = [
    "InklingModelReference",
    "ModelLayout",
]
