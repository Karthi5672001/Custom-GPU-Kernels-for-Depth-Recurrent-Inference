"""PyTorch reference port of Inkling 2 Mini (decode, FP32 or BF16-rounded).

Implements the model equations from the authoritative sources
(llama.cpp `inkling2.cpp`/`inkling2-loop.cpp`, the splash project's
executable NumPy reference, and the gufo FORWARD.md tensor mapping)
against GGUF tensors loaded by `reference/gguf_loader.py`.

Modes:
* ``rounding="fp32"``: FP32 throughout (matches splash `--rows fp32`).
* ``rounding="bf16"``: FP32 compute with BF16 rounding (round-to-nearest
  even, kept in FP32) at the points the BF16 source rounds, per splash:
  normed attention/FFN inputs, gate down-projection input/output,
  q/k/v/relative/sink/gate/output/dynamic-tap projection outputs,
  q/relative after clip and log-scale, k after clip, v after norm,
  convolution outputs, gated context, eager-attention scores/bias/
  probabilities/context, expert projections/activations, MoE output,
  layer output, embedding-norm output, head norm + lm_head output
  (softcap stays FP32).  Block mixes, message gates (except down
  input/output), residual sums and the router stay FP32.

The monolithic `decode_token` path and the executor adapter
(`ExecutorPortAdapter`, used with `loop.loop_executor`) share the same
attention/FFN halves, so both exercise identical equations.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass

import torch

from kernels.decode_attention import decode_attention
from kernels.prefill_attention import prefill_attention
from kernels.q8_grouped_gemm import q8_grouped_expert_gemm
from kernels.q8_grouped_gemm_static import q8_grouped_expert_gemm_static
from loop.contract import CONTRACT
from reference.gguf_loader import GGUFLoader

CLIP_EPSILON = 1e-6
ROUTING_EPSILON = 1e-20
_MIX_EPSILON = 1e-6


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


def _block_mix(states, current, queries, eps=_MIX_EPSILON):
    """Softmax mix over [states..., current] normed, per query row."""
    normed = _unweighted_norm(
        torch.stack([*states, current], dim=0), eps
    )
    scores = normed @ queries.T / math.sqrt(current.shape[-1])
    weights = torch.softmax(scores, dim=0)
    return weights.T @ normed


class InklingModelReference:
    """Single-sequence decode port over a GGUFLoader."""

    def __init__(
        self,
        loader: GGUFLoader,
        device="cpu",
        rounding="fp32",
        expert_cache_size: int = 64,
        q8_cache_bytes: int = 4 * 1024**3,
        preload_core_experts: bool = False,
        preload_all_experts: bool = False,
    ):
        if rounding not in ("fp32", "bf16"):
            raise ValueError(
                f"rounding must be 'fp32' or 'bf16', received {rounding!r}"
            )
        self._loader = loader
        self._device = torch.device(device)
        self._rounding_mode = rounding
        self._expert_cache_size = expert_cache_size
        self._expert_cache: OrderedDict[
            tuple[int, str, int], torch.Tensor
        ] = OrderedDict()
        # Resident Q8 expert blocks (scales+quants on device), byte-budgeted.
        self._q8_cache_bytes = q8_cache_bytes
        self._q8_cache_current = 0
        self._q8_block_cache: OrderedDict[
            tuple[int, int], tuple[torch.Tensor, ...]
        ] = OrderedDict()
        self._q8_cache_stats = {"hits": 0, "misses": 0}
        # Full-layer Q8 blocks for the grouped expert GEMM (prefill path):
        # layer -> (gate_up scales/quants, down scales/quants) on device.
        self._q8_layer_cache: OrderedDict[
            int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = OrderedDict()
        self._q8_layer_capacity = 2
        self.layout = self._read_layout()
        self._device_cache: dict[str, torch.Tensor] = {}
        # Optional per-application trace: list of (slot, attn_out, ffn_out).
        self.record_trace = False
        self.trace: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        self.reset()
        if preload_all_experts:
            self.preload_all_expert_blocks()
        elif preload_core_experts:
            self.preload_core_expert_blocks()

    def _pin_expert_layers(self, layers, label: str) -> None:
        """Pin the given layers' full Q8 expert blocks on device.

        Raises RuntimeError if free VRAM is insufficient (estimated
        from tensor shapes before loading anything).
        """
        layers = [
            layer for layer in layers if self._q8_experts_available(layer)
        ]
        if not layers:
            return
        if self._device.type != "cuda":
            raise ValueError(f"{label} requires CUDA")
        self._q8_layer_capacity = max(
            self._q8_layer_capacity, len(layers)
        )
        needed = 0
        for layer in layers:
            for name in ("ffn_gate_up_exps", "ffn_down_exps"):
                record_shape = self._loader.tensor_shape(
                    f"blk.{layer}.{name}.weight"
                )
                elems = 1
                for dim in record_shape:
                    elems *= dim
                # Stored as FP16 scales + int8 quants: 34 bytes/block
                # (plus one spare block's worth as headroom).
                needed += (elems // 32) * 34 + elems // 32 * 2 // 2
        free_bytes, _ = torch.cuda.mem_get_info(self._device)
        # Already-resident layers don't consume new memory.
        resident = sum(
            1 for layer in layers if layer in self._q8_layer_cache
        )
        if resident:
            needed -= needed * resident // max(len(layers), 1)
        if needed > free_bytes:
            raise RuntimeError(
                f"{label} needs ~{needed / 1e9:.1f} GB, "
                f"only {free_bytes / 1e9:.1f} GB free on {self._device}"
            )
        for layer in layers:
            self._q8_expert_blocks(layer)

    def preload_core_expert_blocks(self) -> None:
        """Pin all core layers' Q8 expert blocks on device (~13 GB).

        Eliminates per-token expert IO/dequantization during decode:
        every routed expert in layers 6-17 is already resident.
        Raises RuntimeError if free VRAM is insufficient.
        """
        core_layers = list(
            range(self.layout.loop_start, self.layout.loop_end)
        )
        self._pin_expert_layers(core_layers, "preloading core experts")

    def preload_all_expert_blocks(self) -> None:
        """Pin every layer's Q8 expert blocks on device (~26 GB).

        Decode then touches no expert IO at all (prelude/coda layers
        included); remaining per-token cost is launch/sync overhead.
        Raises RuntimeError if free VRAM is insufficient.
        """
        self._pin_expert_layers(
            list(range(self.layout.layers)),
            "preloading all experts",
        )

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
        self._kv: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._conv_hist: dict[tuple[int, str], torch.Tensor] = {}
        self.trace = []

    def _round(self, x: torch.Tensor) -> torch.Tensor:
        if self._rounding_mode == "bf16":
            return x.to(torch.bfloat16).float()
        return x

    def _weight(self, name: str) -> torch.Tensor:
        cached = self._device_cache.get(name)
        if cached is None:
            cached = self._loader.tensor(name).to(
                device=self._device, dtype=torch.float32
            )
            self._device_cache[name] = cached
        return cached

    # Weights cast to BF16 in bf16 rounding mode (tensor-core matmuls);
    # router, forget/gain controllers, norms and clip scales stay FP32
    # to match the source's FP32 islands.
    _BF16_WEIGHT_NAMES = frozenset(
        {
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_rel",
            "attn_gate",
            "attn_output",
            "loop_q_ctrl_down",
            "loop_k_ctrl_down",
            "loop_v_ctrl_down",
            "loop_ffn_ctrl_down",
        }
    )

    def expert_cache_stats(self) -> dict:
        """Q8 block-cache counters: hits, misses, hit_rate, entries, bytes."""
        hits = self._q8_cache_stats["hits"]
        misses = self._q8_cache_stats["misses"]
        total = hits + misses
        return {
            "hits": hits,
            "misses": misses,
            "hit_rate": (hits / total) if total else 0.0,
            "block_entries": len(self._q8_block_cache),
            "block_bytes": self._q8_cache_current,
            "layer_entries": len(self._q8_layer_cache),
        }

    def _layer_weight(self, layer: int, name: str) -> torch.Tensor:
        full_name = f"blk.{layer}.{name}.weight"
        cached = self._device_cache.get(full_name)
        if cached is not None:
            return cached
        tensor = self._loader.tensor(full_name)
        if (
            self._rounding_mode == "bf16"
            and name in self._BF16_WEIGHT_NAMES
        ):
            # BF16 tensor-core path only in bf16 rounding mode.
            tensor = tensor.to(device=self._device, dtype=torch.bfloat16)
        else:
            tensor = tensor.to(device=self._device, dtype=torch.float32)
        self._device_cache[full_name] = tensor
        return tensor

    def _proj(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """``x @ weight.T`` with BF16 tensor-core path in bf16 mode.

        Only activates when the weight was BF16-cast (bf16 rounding
        mode, listed projections); FP32 mode is a plain matmul.
        """
        if weight.dtype == torch.bfloat16:
            return (x.to(torch.bfloat16) @ weight.T).float()
        return x @ weight.T

    def _has(self, layer: int, name: str) -> bool:
        return self._loader.has(f"blk.{layer}.{name}.weight")

    def _expert_weight(self, layer: int, name: str, expert: int) -> torch.Tensor:
        cache_key = (layer, name, expert)
        cached = self._expert_cache.get(cache_key)
        if cached is not None:
            self._expert_cache.move_to_end(cache_key)
            return cached
        matrix = self._loader.tensor_outer_slice(
            f"blk.{layer}.{name}.weight", expert, expert + 1
        )[0].to(device=self._device, dtype=torch.float32)
        scale_name = f"blk.{layer}.{name}.scale"
        if self._loader.has(scale_name):
            scale = self._loader.tensor(scale_name).to(
                device=self._device, dtype=torch.float32
            )
            matrix = matrix * scale[expert]
        if self._expert_cache_size > 0:
            self._expert_cache[cache_key] = matrix
            while len(self._expert_cache) > self._expert_cache_size:
                self._expert_cache.popitem(last=False)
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
        return self._round((out + x) / math.sqrt(terms))

    def _gate(self, x, message, down, forget, gain, eps):
        joined = self._round(
            torch.cat(
                (_unweighted_norm(x, eps), _unweighted_norm(message, eps)),
                dim=-1,
            )
        )
        gate = self._round(self._proj(joined, down))
        return (1.0 - torch.tanh(forget @ gate)) * x + torch.tanh(
            gain @ gate
        ) * message

    def _get_expert_blocks(self, layer: int, expert: int):
        """Cached on-device Q8 blocks for one expert (both matrices).

        Full-layer resident blocks (preloaded core layers) take
        precedence: slices are views into the layer tensors.
        """
        layer_cached = self._q8_layer_cache.get(layer)
        if layer_cached is not None:
            self._q8_layer_cache.move_to_end(layer)
            self._q8_cache_stats["hits"] += 1
            gu_s, gu_q, dn_s, dn_q = layer_cached
            return (
                gu_s[expert],
                gu_q[expert],
                dn_s[expert],
                dn_q[expert],
            )
        key = (layer, expert)
        cached = self._q8_block_cache.get(key)
        if cached is not None:
            self._q8_block_cache.move_to_end(key)
            self._q8_cache_stats["hits"] += 1
            return cached
        self._q8_cache_stats["misses"] += 1
        gu_scales, gu_quants = self._loader.q8_expert_blocks(
            f"blk.{layer}.ffn_gate_up_exps.weight", expert
        )
        dn_scales, dn_quants = self._loader.q8_expert_blocks(
            f"blk.{layer}.ffn_down_exps.weight", expert
        )
        blocks = tuple(
            t.to(device=self._device)
            for t in (gu_scales, gu_quants, dn_scales, dn_quants)
        )
        entry_bytes = sum(
            t.numel() * t.element_size() for t in blocks
        )
        self._q8_block_cache[key] = blocks
        self._q8_cache_current += entry_bytes
        while self._q8_cache_current > self._q8_cache_bytes and (
            len(self._q8_block_cache) > 1
        ):
            _, evicted = self._q8_block_cache.popitem(last=False)
            self._q8_cache_current -= sum(
                t.numel() * t.element_size() for t in evicted
            )
        return blocks

    def _moe_cuda_single(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        """Single-token MoE via resident Q8 blocks + grouped GEMM."""
        layout = self.layout
        router = self._layer_weight(layer, "ffn_gate_inp")
        bias = self._weight(f"blk.{layer}.exp_probs_b.bias")
        scores = torch.sigmoid(router @ x)
        chosen = torch.topk(scores + bias, layout.experts_per_token).indices
        chosen_scores = scores[chosen]
        weights = chosen_scores / (
            chosen_scores.sum() + ROUTING_EPSILON
        ) * layout.route_scale

        layer_cached = self._q8_layer_cache.get(layer)
        if layer_cached is not None:
            # Resident full-layer blocks: static GEMM reads the expert
            # id in-kernel, so no gather copy and no host sync.
            self._q8_layer_cache.move_to_end(layer)
            self._q8_cache_stats["hits"] += int(chosen.numel())
            gu_scales, gu_quants, dn_scales, dn_quants = layer_cached
            gate_up_ids = chosen.unsqueeze(0)
            down_ids = chosen.reshape(-1, 1)
        else:
            # Compact the chosen experts (sorted unique) and remap ids
            # to compact positions; the GEMM indexes blocks by id.
            present = torch.unique(chosen, sorted=True)
            compact_ids = torch.searchsorted(present, chosen)
            blocks_by_expert = {
                int(e): self._get_expert_blocks(layer, int(e))
                for e in present.tolist()
            }
            ordered_blocks = [
                blocks_by_expert[int(e)] for e in present.tolist()
            ]
            gu_scales = torch.stack([b[0] for b in ordered_blocks])
            gu_quants = torch.stack([b[1] for b in ordered_blocks])
            dn_scales = torch.stack([b[2] for b in ordered_blocks])
            dn_quants = torch.stack([b[3] for b in ordered_blocks])
            gate_up_ids = compact_ids.unsqueeze(0)
            down_ids = compact_ids.reshape(-1, 1)
        gate_up = q8_grouped_expert_gemm_static(
            x.unsqueeze(0), gate_up_ids, gu_scales, gu_quants
        )[0]
        gate_up = self._round(gate_up)
        gate, up = torch.split(gate_up, layout.expert_intermediate, dim=-1)
        activation = (
            torch.tanh(gate / layout.gate_softcap) * layout.gate_softcap
            * torch.sigmoid(gate)
            * torch.tanh(up / layout.up_softcap) * layout.up_softcap
        )
        activation = self._round(activation)

        down_out = q8_grouped_expert_gemm_static(
            activation,
            down_ids,
            dn_scales,
            dn_quants,
        ).reshape(-1, layout.hidden)
        down_out = self._round(down_out)
        return self._round((weights.unsqueeze(-1) * down_out).sum(dim=0))

    def _q8_experts_available(self, layer: int) -> bool:
        """True when both expert tensors are Q8_0 (the Q8 block paths)."""
        return all(
            self._loader.tensor_type_id(f"blk.{layer}.{name}.weight") == 8
            for name in ("ffn_gate_up_exps", "ffn_down_exps")
        )

    def _moe(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and self._q8_experts_available(layer):
            return self._moe_cuda_single(layer, x)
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
            gate, up = torch.split(
                self._round(gate_up @ x), layout.expert_intermediate
            )
            activation = (
                torch.tanh(gate / layout.gate_softcap) * layout.gate_softcap
                * torch.sigmoid(gate)
                * torch.tanh(up / layout.up_softcap) * layout.up_softcap
            )
            expert_out = self._round(down @ self._round(activation))
            out = out + weight * expert_out
        return self._round(out)

    # -- halves ------------------------------------------------------------
    def _attention_core(self, slot, layer, inputs, position):
        """Attention from post-norm Q/K/V inputs [D] each -> attn output."""
        layout = self.layout
        eps = layout.norm_eps
        sliding = layout.sliding[layer]
        heads, kv_heads, dim = (
            layout.heads,
            layout.kv_heads,
            layout.head_dim,
        )
        q_in, k_in, v_in = inputs

        tau = 1.0
        if not sliding:
            tau = 1.0 + layout.log_scale_alpha * math.log(
                max((position + 1) / layout.log_scale_floor, 1.0)
            )

        q = self._round(self._proj(q_in, self._layer_weight(layer, "attn_q"))).view(
            heads, dim
        )
        q = self._round(
            _l2_clip(q * self._layer_weight(layer, "attn_q_clip"), layout.qk_clip)
        )
        q = self._round(q * tau)

        rel = self._round(self._proj(q_in, self._layer_weight(layer, "attn_rel"))).view(
            heads, layout.relative_length
        )
        rel = self._round(
            _l2_clip(
                rel * self._layer_weight(layer, "attn_rel_clip"),
                layout.relative_clip,
            )
        )
        rel = self._round(rel * tau)

        sink = self._round(self._layer_weight(layer, "attn_sink_proj") @ q_in)
        gate = self._round(self._proj(q_in, self._layer_weight(layer, "attn_gate")))

        convolved = []
        for x_in, kind in ((k_in, "k"), (v_in, "v")):
            projected = self._round(self._proj(x_in, self._layer_weight(layer, f"attn_{kind}")))
            dynamic = None
            if not sliding:
                dynamic = self._round(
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
        k = self._round(_l2_clip(convolved[0], layout.qk_clip))
        v = self._round(_unweighted_norm(convolved[1], eps))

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

        group = heads // kv_heads
        keys_expanded = keys.repeat_interleave(group, dim=0)
        values_expanded = values.repeat_interleave(group, dim=0)
        # Splash/eager rounds the raw qk product and the scaled scores
        # separately; keep the two roundings distinct in bf16 mode.
        scores = self._round(torch.einsum("hd,hsd->hs", q, keys_expanded))
        scores = self._round(scores / math.sqrt(dim))
        table = self._layer_weight(layer, "attn_rel_bias")
        distances = position - positions
        extent = table.shape[0]
        bias_index = distances.clamp(0, extent - 1)
        bias = self._round(torch.einsum("hd,sd->hs", rel, table[bias_index]))
        bias = torch.where(
            (distances < extent).unsqueeze(0), bias, torch.zeros_like(bias)
        )
        scores = self._round(scores + bias)
        peak = torch.maximum(scores.amax(dim=-1), sink)
        exp_scores = torch.exp(scores - peak.unsqueeze(-1))
        denom = exp_scores.sum(dim=-1) + torch.exp(sink - peak)
        probs = self._round(exp_scores / denom.unsqueeze(-1))
        context = self._round(torch.einsum("hs,hsd->hd", probs, values_expanded))

        gated = self._round(
            context.reshape(heads * dim) * torch.sigmoid(gate)
        )
        attn_projected = self._round(
            self._proj(gated, self._layer_weight(layer, "attn_output"))
        )
        attn_out = self._short_conv(
            slot,
            "attn",
            attn_projected,
            self._layer_weight(layer, "attn_post_conv"),
        )
        self._trace_attn(slot, attn_out)
        return attn_out

    def _ffn_core(self, slot, layer, moe_input):
        moe_out = self._moe(layer, moe_input)
        ffn_out = self._short_conv(
            slot,
            "ffn",
            moe_out,
            self._layer_weight(layer, "ffn_post_conv"),
        )
        self._trace_ffn(slot, ffn_out)
        return ffn_out

    def _trace_attn(self, slot, attn_out):
        if self.record_trace:
            self.trace.append((slot, attn_out.clone(), None))

    def _trace_ffn(self, slot, ffn_out):
        if not self.record_trace:
            return
        for idx in range(len(self.trace) - 1, -1, -1):
            if self.trace[idx][0] == slot and self.trace[idx][2] is None:
                self.trace[idx] = (slot, self.trace[idx][1], ffn_out.clone())
                return
        self.trace.append((slot, None, ffn_out.clone()))

    # -- batched (prefill) primitives --------------------------------------
    def _block_mix_batched(self, states, current, queries, eps=_MIX_EPSILON):
        normed = _unweighted_norm(
            torch.stack([*states, current], dim=1), eps
        )
        scores = torch.einsum(
            "bsd,qd->bsq", normed, queries
        ) / math.sqrt(current.shape[-1])
        weights = torch.softmax(scores, dim=1)
        return torch.einsum("bsq,bsd->bqd", weights, normed)

    def _gate_batched(self, x, message, down, forget, gain, eps):
        joined = self._round(
            torch.cat(
                (_unweighted_norm(x, eps), _unweighted_norm(message, eps)),
                dim=-1,
            )
        )
        gate = self._round(self._proj(joined, down))
        return (1.0 - torch.tanh(gate @ forget.T)) * x + torch.tanh(
            gate @ gain.T
        ) * message

    def _short_conv_batched(self, slot, name, x, taps, dynamic=None):
        width = taps.shape[-1]
        key = (slot, name)
        history = self._conv_hist.get(key)
        if history is None:
            history = torch.zeros(
                (width - 1, x.shape[-1]),
                device=x.device,
                dtype=torch.float32,
            )
        window = torch.cat((history, x), dim=0)
        count, channels = x.shape
        out = torch.zeros_like(x)
        for lag in range(width):
            rows = window[width - 1 - lag : width - 1 - lag + count]
            if dynamic is not None:
                group = channels // dynamic.shape[1]
                tap = taps[:, width - 1 - lag].unsqueeze(0) + dynamic[
                    :, :, lag
                ].repeat_interleave(group, dim=1)
                out = out + tap * rows
            else:
                out = out + taps[:, width - 1 - lag] * rows
        terms = 2 * width + 1 if dynamic is not None else width + 1
        self._conv_hist[key] = (
            window[-(width - 1):] if width > 1 else window[:0]
        )
        return self._round((out + x) / math.sqrt(terms))

    def _q8_expert_blocks(self, layer: int):
        cached = self._q8_layer_cache.get(layer)
        if cached is not None:
            self._q8_layer_cache.move_to_end(layer)
            return cached
        blocks = []
        for name, rows, cols in (
            ("ffn_gate_up_exps", 2304, 2304),
            ("ffn_down_exps", 2304, 1152),
        ):
            scales, quants = self._loader.q8_matrix(
                f"blk.{layer}.{name}.weight", 0, self.layout.experts
            )
            scales = scales.reshape(
                self.layout.experts, rows, cols // 32
            ).to(device=self._device)
            quants = quants.reshape(
                self.layout.experts, rows, cols // 32, 32
            ).to(device=self._device)
            blocks.extend([scales, quants])
        result = tuple(blocks)
        self._q8_layer_cache[layer] = result
        while len(self._q8_layer_cache) > self._q8_layer_capacity:
            self._q8_layer_cache.popitem(last=False)
        return result

    def _moe_batched(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        layout = self.layout
        router = self._layer_weight(layer, "ffn_gate_inp")
        bias = self._weight(f"blk.{layer}.exp_probs_b.bias")
        scores = torch.sigmoid(x @ router.T)
        chosen = torch.topk(
            scores + bias, layout.experts_per_token, dim=-1
        ).indices
        chosen_scores = torch.gather(scores, 1, chosen)
        weights = chosen_scores / (
            chosen_scores.sum(dim=-1, keepdim=True) + ROUTING_EPSILON
        ) * layout.route_scale

        if (
            x.is_cuda
            and x.shape[0] >= 32
            and self._q8_experts_available(layer)
        ):
            # Grouped Q8 GEMM path (prefill): resident per-layer blocks,
            # one grouped launch per projection instead of per-expert
            # dequantize+matmul loops.
            gu_scales, gu_quants, dn_scales, dn_quants = (
                self._q8_expert_blocks(layer)
            )
            gate_up = q8_grouped_expert_gemm(
                x, chosen, gu_scales, gu_quants
            )
            gate_up = self._round(gate_up)
            gate, up = torch.split(
                gate_up, layout.expert_intermediate, dim=-1
            )
            activation = (
                torch.tanh(gate / layout.gate_softcap) * layout.gate_softcap
                * torch.sigmoid(gate)
                * torch.tanh(up / layout.up_softcap) * layout.up_softcap
            )
            activation = self._round(activation)
            num_tokens, num_slots = chosen.shape
            flat_activation = activation.reshape(
                num_tokens * num_slots, layout.expert_intermediate
            )
            down_out = q8_grouped_expert_gemm(
                flat_activation,
                chosen.reshape(-1, 1),
                dn_scales,
                dn_quants,
            ).reshape(num_tokens, num_slots, -1)
            down_out = self._round(down_out)
            return self._round(
                (down_out * weights.unsqueeze(-1)).sum(dim=1)
            )

        out = torch.zeros_like(x)
        for expert_idx in torch.unique(chosen).tolist():
            rows_mask = chosen == expert_idx
            row_idx, slot_idx = torch.nonzero(rows_mask, as_tuple=True)
            gate_up = self._expert_weight(layer, "ffn_gate_up_exps", expert_idx)
            down = self._expert_weight(layer, "ffn_down_exps", expert_idx)
            gate, up = torch.split(
                self._round(x[row_idx] @ gate_up.T),
                layout.expert_intermediate,
                dim=-1,
            )
            activation = (
                torch.tanh(gate / layout.gate_softcap) * layout.gate_softcap
                * torch.sigmoid(gate)
                * torch.tanh(up / layout.up_softcap) * layout.up_softcap
            )
            expert_out = self._round(down @ self._round(activation).T).T
            out[row_idx] += weights[row_idx, slot_idx].unsqueeze(-1) * expert_out
        return self._round(out)

    def _attention_core_batched(self, slot, layer, inputs, position_start):
        layout = self.layout
        eps = layout.norm_eps
        sliding = layout.sliding[layer]
        heads, kv_heads, dim = (
            layout.heads,
            layout.kv_heads,
            layout.head_dim,
        )
        q_in, k_in, v_in = inputs
        count = q_in.shape[0]
        positions_row = torch.arange(
            position_start, position_start + count, device=q_in.device
        )

        if sliding:
            tau = torch.ones(count, device=q_in.device)
        else:
            ratios = (positions_row.float() + 1) / layout.log_scale_floor
            tau = 1.0 + layout.log_scale_alpha * torch.log(
                torch.clamp(ratios, min=1.0)
            )

        q = self._round(self._proj(q_in, self._layer_weight(layer, "attn_q"))).view(
            count, heads, dim
        )
        q = self._round(
            _l2_clip(q * self._layer_weight(layer, "attn_q_clip"), layout.qk_clip)
        )
        q = self._round(q * tau.view(count, 1, 1))

        rel = self._round(
            self._proj(q_in, self._layer_weight(layer, "attn_rel"))
        ).view(count, heads, layout.relative_length)
        rel = self._round(
            _l2_clip(
                rel * self._layer_weight(layer, "attn_rel_clip"),
                layout.relative_clip,
            )
        )
        rel = self._round(rel * tau.view(count, 1, 1))

        sink = self._round(q_in @ self._layer_weight(layer, "attn_sink_proj").T)
        gate = self._round(self._proj(q_in, self._layer_weight(layer, "attn_gate")))

        convolved = []
        for x_in, kind in ((k_in, "k"), (v_in, "v")):
            projected = self._round(
                self._proj(x_in, self._layer_weight(layer, f"attn_{kind}"))
            )
            dynamic = None
            if not sliding:
                dynamic = self._round(
                    x_in
                    @ self._layer_weight(layer, f"attn_{kind}_conv_proj").T
                ).view(count, kv_heads, layout.conv_taps)
            conv_out = self._short_conv_batched(
                slot,
                kind,
                projected,
                self._layer_weight(layer, f"attn_{kind}_conv"),
                dynamic,
            )
            convolved.append(conv_out.view(count, kv_heads, dim))
        k = self._round(_l2_clip(convolved[0], layout.qk_clip))
        v = self._round(_unweighted_norm(convolved[1], eps))

        # Append cache (attend over full concat; store trimmed for SWA).
        if slot in self._kv:
            old_pos, old_keys, old_values = self._kv[slot]
            attend_pos = torch.cat((old_pos, positions_row))
            attend_keys = torch.cat(
                (old_keys, k.transpose(0, 1)), dim=1
            )
            attend_values = torch.cat(
                (old_values, v.transpose(0, 1)), dim=1
            )
        else:
            attend_pos = positions_row
            attend_keys = k.transpose(0, 1)
            attend_values = v.transpose(0, 1)
        if sliding:
            keep = slice(-(layout.window - 1), None)
            self._kv[slot] = (
                attend_pos[keep],
                attend_keys[:, keep, :],
                attend_values[:, keep, :],
            )
        else:
            self._kv[slot] = (attend_pos, attend_keys, attend_values)

        if q.is_cuda:
            # Fused flash-style kernel (online softmax, sink, rel bias,
            # SWA mask) -- avoids dense [B, H, S] score materialisation.
            # Large chunks use the tiled prefill kernel (tl.dot, KV
            # tiles shared across query blocks): 1.4-3.0x vs the
            # per-row decode kernel at T>=128 (bench_prefill_attention).
            attn_kernel = (
                prefill_attention if count >= 64 else decode_attention
            )
            extra_kwargs = (
                {"skip_window_blocks": True}
                if attn_kernel is prefill_attention
                else {}
            )
            context = attn_kernel(
                q,
                attend_keys,
                attend_values,
                rel,
                self._layer_weight(layer, "attn_rel_bias"),
                sink,
                positions_row,
                attend_pos,
                sliding=sliding,
                window=layout.window,
                rounding=self._rounding_mode,
                **extra_kwargs,
            )
        else:
            group = heads // kv_heads
            keys_expanded = attend_keys.repeat_interleave(group, dim=0)
            values_expanded = attend_values.repeat_interleave(group, dim=0)
            scores = self._round(
                torch.einsum("bhd,hsd->bhs", q, keys_expanded)
            )
            scores = self._round(scores / math.sqrt(dim))

            table = self._layer_weight(layer, "attn_rel_bias")
            distances = positions_row.unsqueeze(1) - attend_pos.unsqueeze(0)
            extent = table.shape[0]
            bias_index = distances.clamp(0, extent - 1)
            bias = self._round(
                torch.einsum("bhd,bsd->bhs", rel, table[bias_index])
            )
            bias = torch.where(
                (distances < extent).unsqueeze(1), bias, torch.zeros_like(bias)
            )
            scores = self._round(scores + bias)

            visible = distances >= 0
            if sliding:
                visible = visible & (distances < layout.window)
            scores = torch.where(
                visible.unsqueeze(1), scores, torch.full_like(scores, -float("inf"))
            )
            peak = torch.maximum(scores.amax(dim=-1), sink)
            exp_scores = torch.exp(scores - peak.unsqueeze(-1))
            exp_scores = torch.where(
                visible.unsqueeze(1), exp_scores, torch.zeros_like(exp_scores)
            )
            denom = exp_scores.sum(dim=-1) + torch.exp(sink - peak)
            probs = self._round(exp_scores / denom.unsqueeze(-1))
            context = self._round(
                torch.einsum("bhs,hsd->bhd", probs, values_expanded)
            )

        gated = self._round(
            context.reshape(count, heads * dim) * torch.sigmoid(gate)
        )
        attn_projected = self._round(
            self._proj(gated, self._layer_weight(layer, "attn_output"))
        )
        attn_out = self._short_conv_batched(
            slot,
            "attn",
            attn_projected,
            self._layer_weight(layer, "attn_post_conv"),
        )
        self._trace_attn(slot, attn_out)
        return attn_out

    def _ffn_core_batched(self, slot, layer, moe_input):
        moe_out = self._moe_batched(layer, moe_input)
        ffn_out = self._short_conv_batched(
            slot,
            "ffn",
            moe_out,
            self._layer_weight(layer, "ffn_post_conv"),
        )
        self._trace_ffn(slot, ffn_out)
        return ffn_out

    def _application_batched(
        self, slot, layer, hidden, stack, messages, position_start
    ):
        layout = self.layout
        eps = layout.norm_eps
        sliding = layout.sliding[layer]

        if layer == 0 or not self._has(layer, "attn_res_query"):
            inputs = [hidden, hidden, hidden]
        else:
            queries = self._layer_weight(layer, "attn_res_query").reshape(
                -1, layout.hidden
            )
            mixed = self._block_mix_batched(stack, hidden, queries, eps)
            if sliding:
                inputs = [mixed[:, 0], mixed[:, 0], mixed[:, 0]]
            else:
                inputs = [mixed[:, 0], mixed[:, 1], mixed[:, 2]]

        if messages is not None:
            for j, kind in enumerate(("q", "k", "v")):
                inputs[j] = self._gate_batched(
                    inputs[j],
                    messages[:, j],
                    self._layer_weight(layer, f"loop_{kind}_ctrl_down"),
                    self._layer_weight(layer, f"loop_{kind}_ctrl_forget"),
                    self._layer_weight(layer, f"loop_{kind}_ctrl_gain"),
                    eps,
                )

        if sliding:
            norm_w = self._layer_weight(layer, "attn_norm")
            inputs = [self._round(_rms_norm(x, norm_w, eps)) for x in inputs]
        else:
            inputs = [
                self._round(
                    _rms_norm(
                        x,
                        self._layer_weight(layer, f"attn_{kind}_inp_norm"),
                        eps,
                    )
                )
                for x, kind in zip(inputs, ("q", "k", "v"))
            ]

        attn_out = self._attention_core_batched(
            slot, layer, tuple(inputs), position_start
        )

        if layer % layout.block_size == 0:
            stack = [*stack, hidden]
            residual = attn_out
        else:
            residual = hidden + attn_out

        ffn_mix = self._block_mix_batched(
            stack,
            residual,
            self._layer_weight(layer, "ffn_res_query").reshape(1, -1),
            eps,
        )[:, 0]
        if messages is not None:
            ffn_mix = self._gate_batched(
                ffn_mix,
                messages[:, 3],
                self._layer_weight(layer, "loop_ffn_ctrl_down"),
                self._layer_weight(layer, "loop_ffn_ctrl_forget"),
                self._layer_weight(layer, "loop_ffn_ctrl_gain"),
                eps,
            )
        normed = self._round(
            _rms_norm(ffn_mix, self._layer_weight(layer, "ffn_norm"), eps)
        )
        ffn_out = self._ffn_core_batched(slot, layer, normed)
        output = self._round(residual + ffn_out)
        return output, stack

    def _logits_from_final_batched(self, final):
        layout = self.layout
        normed = self._round(
            _rms_norm(
                final, self._weight("output_norm.weight"), layout.norm_eps
            )
        )
        # Output head cached on device after first use (was re-sliced
        # from the file in chunks every call, like the single-token path).
        # Row-chunked GEMM bounds workspace memory at large T.  In bf16
        # mode the head is cached in BF16 (half the footprint; the
        # single-token path keeps the FP32 copy).
        logits = torch.empty(
            (final.shape[0], layout.vocabulary),
            device=self._device,
            dtype=torch.float32,
        )
        if self._rounding_mode == "bf16":
            weight = self._device_cache.get("output.weight.bf16")
            if weight is None:
                # Chunked load: avoids a full FP32 CPU dequant of the
                # 1.7 GB head (allocation-fragile under memory pressure).
                weight = torch.empty(
                    (layout.vocabulary, normed.shape[-1]),
                    device=self._device,
                    dtype=torch.bfloat16,
                )
                for start in range(0, layout.vocabulary, 16384):
                    stop = min(start + 16384, layout.vocabulary)
                    rows = self._loader.tensor_outer_slice(
                        "output.weight", start, stop
                    )
                    weight[start:stop].copy_(
                        rows.to(dtype=torch.bfloat16)
                    )
                weight = weight.contiguous()
                self._device_cache["output.weight.bf16"] = weight
            for row_start in range(0, final.shape[0], 64):
                rows = normed[row_start : row_start + 64].to(torch.bfloat16)
                logits[row_start : row_start + 64] = (
                    rows @ weight.T
                ).float()
        else:
            weight = self._weight("output.weight")[: layout.vocabulary]
            for row_start in range(0, final.shape[0], 64):
                rows = normed[row_start : row_start + 64]
                logits[row_start : row_start + 64] = self._round(
                    rows @ weight.T
                )
        return torch.tanh(logits / layout.logit_softcap) * layout.logit_softcap

    def _prefill_chunk(self, token_ids, position_start) -> torch.Tensor:
        layout = self.layout
        eps = layout.norm_eps

        hidden = torch.stack(
            [self.embedding_row_normed(t) for t in token_ids], dim=0
        )
        stack: list[torch.Tensor] = []
        slot = 0

        for layer in range(layout.loop_start):
            hidden, stack = self._application_batched(
                slot, layer, hidden, stack, None, position_start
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
                    messages = self._block_mix_batched(
                        bank_states, bank_out, msg_query, eps
                    )
                hidden, stack = self._application_batched(
                    slot,
                    layer,
                    hidden,
                    stack,
                    messages,
                    position_start,
                )
                slot += 1

        for layer in range(layout.loop_end, layout.layers):
            hidden, stack = self._application_batched(
                slot, layer, hidden, stack, None, position_start
            )
            slot += 1

        final = self._block_mix_batched(
            stack,
            hidden,
            self._weight("output_res_query.weight").reshape(1, -1),
            eps,
        )[:, 0]
        logits = self._logits_from_final_batched(final)
        return logits

    def prefill(
        self, token_ids, *, chunk_size: int = 512, last_only: bool = False
    ) -> torch.Tensor:
        """Batched prefill over a token sequence; returns logits.

        Shares KV/conv caches and position counter with `decode_token`,
        so prefill followed by decode steps is one continuous sequence.
        Internally chunked (default 512 rows) to bound attention-score
        memory at long contexts.  ``last_only=True`` returns just the
        final row ``[vocab]`` instead of ``[count, vocab]``.
        """
        token_ids = [int(t) for t in token_ids]
        if not token_ids:
            raise ValueError("prefill requires at least one token")
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        chunks = []
        for start in range(0, len(token_ids), chunk_size):
            chunk = token_ids[start : start + chunk_size]
            logits = self._prefill_chunk(chunk, self._position)
            self._position += len(chunk)
            chunks.append(logits[-1:] if last_only else logits)

        if last_only:
            return chunks[-1][0]
        return torch.cat(chunks, dim=0)

    # -- one application ---------------------------------------------------
    def _application(self, slot, layer, hidden, stack, messages):
        layout = self.layout
        eps = layout.norm_eps
        sliding = layout.sliding[layer]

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
                inputs[j] = self._gate(
                    inputs[j],
                    messages[j],
                    self._layer_weight(layer, f"loop_{kind}_ctrl_down"),
                    self._layer_weight(layer, f"loop_{kind}_ctrl_forget"),
                    self._layer_weight(layer, f"loop_{kind}_ctrl_gain"),
                    eps,
                )

        if sliding:
            norm_w = self._layer_weight(layer, "attn_norm")
            inputs = [self._round(_rms_norm(x, norm_w, eps)) for x in inputs]
        else:
            inputs = [
                self._round(
                    _rms_norm(
                        x,
                        self._layer_weight(layer, f"attn_{kind}_inp_norm"),
                        eps,
                    )
                )
                for x, kind in zip(inputs, ("q", "k", "v"))
            ]

        attn_out = self._attention_core(
            slot, layer, tuple(inputs), self._position
        )

        if layer % layout.block_size == 0:
            stack = [*stack, hidden]
            residual = attn_out
        else:
            residual = hidden + attn_out

        ffn_mix = _block_mix(
            stack,
            residual,
            self._layer_weight(layer, "ffn_res_query").reshape(1, -1),
            eps,
        )[0]
        if messages is not None:
            ffn_mix = self._gate(
                ffn_mix,
                messages[3],
                self._layer_weight(layer, "loop_ffn_ctrl_down"),
                self._layer_weight(layer, "loop_ffn_ctrl_forget"),
                self._layer_weight(layer, "loop_ffn_ctrl_gain"),
                eps,
            )
        normed = self._round(
            _rms_norm(ffn_mix, self._layer_weight(layer, "ffn_norm"), eps)
        )
        ffn_out = self._ffn_core(slot, layer, normed)
        output = self._round(residual + ffn_out)
        return output, stack

    # -- head ---------------------------------------------------------------
    def _logits_from_final(self, final: torch.Tensor) -> torch.Tensor:
        layout = self.layout
        normed = self._round(
            _rms_norm(
                final, self._weight("output_norm.weight"), layout.norm_eps
            )
        )
        # Output head cached on device after first use (was re-sliced
        # from the file in chunks every token: ~1.8 GB/token of HtoD).
        weight = self._weight("output.weight")[: layout.vocabulary]
        logits = self._round(weight @ normed)
        return torch.tanh(logits / layout.logit_softcap) * layout.logit_softcap

    def embedding_row_normed(self, token_id: int) -> torch.Tensor:
        """The normed embedding hidden state entering application 0."""
        row = self._loader.tensor_outer_slice(
            "token_embd.weight", token_id, token_id + 1
        )[0].to(device=self._device, dtype=torch.float32)
        return self._round(
            _rms_norm(row, self._weight("token_embd_norm.weight"), self.layout.norm_eps)
        )

    def _embedding_matrix_device(self) -> torch.Tensor:
        """FP32 embedding matrix on the device (cached, ~1.85 GB).

        Same dequantized values as the per-row file slice, so a gathered
        row is bit-identical -- but the per-token cost becomes one device
        gather instead of a CPU dequant + H2D (measured 259 us/token).
        """
        cached = self._device_cache.get("token_embd.weight.fp32")
        if cached is None:
            rows = self._loader.tensor_shape("token_embd.weight")[0]
            chunks = [
                self._loader.tensor_outer_slice(
                    "token_embd.weight", start, min(start + 16384, rows)
                )
                for start in range(0, rows, 16384)
            ]
            cached = torch.cat(chunks, dim=0).to(
                device=self._device, dtype=torch.float32
            )
            self._device_cache["token_embd.weight.fp32"] = cached
        return cached

    def embedding_row_normed_device(self, token_id: int) -> torch.Tensor:
        """Device-resident variant of :meth:`embedding_row_normed`."""
        row = self._embedding_matrix_device()[token_id]
        return self._round(
            _rms_norm(row, self._weight("token_embd_norm.weight"), self.layout.norm_eps)
        )

    def embedding_rows_normed(self, token_ids) -> torch.Tensor:
        """Batched ``embedding_row_normed`` for a sequence of ids.

        Gathers from the loader-cached CPU embedding matrix (the
        same dequantized FP32 values the per-row slice path reads)
        and transfers once per chunk, instead of a file slice +
        HtoD copy per token.  Kept CPU-resident: a device-resident
        copy (+1.84 GB FP32) overcommits VRAM next to the preloaded
        experts and graph pools, causing WDDM paging stalls.
        """
        ids = torch.tensor(
            [int(t) for t in token_ids], dtype=torch.long
        )
        rows = (
            self._loader.tensor("token_embd.weight")
            .index_select(0, ids)
            .to(device=self._device)
        )
        return self._round(
            _rms_norm(
                rows,
                self._weight("token_embd_norm.weight"),
                self.layout.norm_eps,
            )
        )

    # -- decode ------------------------------------------------------------
    def decode_token(self, token_id: int) -> torch.Tensor:
        """One decode step; returns softcapped logits [vocab_unpadded]."""
        layout = self.layout
        eps = layout.norm_eps

        hidden = self.embedding_row_normed(token_id)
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
        logits = self._logits_from_final(final)
        self._position += 1
        return logits

    def forward_tokens(self, token_ids) -> torch.Tensor:
        """Decode a token sequence (decode-style, exact causal)."""
        return torch.stack(
            [self.decode_token(int(t)) for t in token_ids], dim=0
        )


class ExecutorPortAdapter:
    """Adapt a model port to the executor's attention/MoE callables.

    The executor owns scheduling, mixes and the state bank; this adapter
    runs the port's attention/FFN halves for single-token (T=1) visits,
    sharing the port's per-slot KV/conv caches.  In BF16 rounding mode
    the MoE callable returns a delta that lands the bank's active sum
    exactly on the rounded layer output (matching the monolithic path).
    """

    def __init__(self, model: InklingModelReference):
        self._model = model
        # Sync with the port's counter so attaching after a prefill
        # (position > 0) uses correct absolute positions.
        self._position = model._position

    def attention_fn(self, visit, inputs):
        if inputs.input_qkv is None:
            raise ValueError("adapter requires AttentionInputs.input_qkv")
        if inputs.input_qkv.shape[0] == 1:
            stream_inputs = tuple(
                inputs.input_qkv[0, s].float() for s in range(3)
            )
            out = self._model._attention_core(
                visit.visit_index,
                visit.layer_idx,
                stream_inputs,
                self._position,
            )
            return out.unsqueeze(0).to(inputs.current_mix.dtype)
        stream_inputs = tuple(
            inputs.input_qkv[:, s].float() for s in range(3)
        )
        out = self._model._attention_core_batched(
            visit.visit_index,
            visit.layer_idx,
            stream_inputs,
            self._position,
        )
        return out.to(inputs.current_mix.dtype)

    def moe_fn(self, visit, inputs):
        count = inputs.moe_input.shape[0]
        if count == 1:
            ffn_out = self._model._ffn_core(
                visit.visit_index,
                visit.layer_idx,
                inputs.moe_input[0].float(),
            )
            ffn_out = ffn_out.unsqueeze(0)
        else:
            ffn_out = self._model._ffn_core_batched(
                visit.visit_index,
                visit.layer_idx,
                inputs.moe_input.float(),
            )
        if self._model._rounding_mode == "bf16":
            residual = inputs.current_sources[:, -1].float()
            delta = self._model._round(residual + ffn_out) - residual
        else:
            delta = ffn_out
        if visit.visit_index == 47:
            self._position += count
            self._model._position += count
        return delta.to(inputs.moe_input.dtype)


__all__ = [
    "CONTRACT",
    "ExecutorPortAdapter",
    "InklingModelReference",
    "ModelLayout",
]
