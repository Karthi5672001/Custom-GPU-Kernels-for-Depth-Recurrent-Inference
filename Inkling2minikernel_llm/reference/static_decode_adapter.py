"""Graph-capturable static-buffer decode adapter for the executor.

``StaticDecodeAdapter`` mirrors ``ExecutorPortAdapter`` (single-token
attention/MoE halves from the model port) but keeps all recurrent
state in preallocated buffers with static shapes:

- KV cache: ``[slots, kv_heads, max_len, head_dim]`` buffers written
  by ``index_copy_`` at the position held in a device tensor, read by
  the ``decode_attention`` kernel over the full buffer (entries past
  the current position are masked by absolute key positions).
- Short-conv history: one preallocated buffer updated in place.
- Position: device tensor set from the host before each replay.

This makes one full 48-visit executor schedule capturable in a CUDA
Graph (see ``GraphedAssembledDecoder``).  The monolithic port remains
the correctness oracle; this adapter is validated against it.
Prefill/state transfer: ``load_state_from_port`` copies a port that
has run ``prefill``/``decode_token`` into the static buffers.
"""

from __future__ import annotations

import os

import torch

from kernels.attn_out_proj import gate_out_projection
from kernels.attn_scale import l2_clip, rms_norm
from kernels.decode_attention import decode_attention
from kernels.kv_q8 import quantize_kv
from kernels.moe_activation import moe_activation
from kernels.q4k_grouped_gemm import q4k_grouped_expert_gemm_static
from kernels.q6k_head import q6k_head_gemv
from kernels.q8_gemv_cuda import (
    bf16_gemv_gated,
    cuda_gemv_available,
    q8_gemv_cuda,
)
from kernels.q8_grouped_gemm_static import q8_grouped_expert_gemm_static
from kernels.q8_head import q8_head_gemv
from kernels.router_fusion import router_scores, router_weights
from kernels.short_conv import short_conv_fused
from kernels.tau_round import tau_round
from reference.model_reference import (
    CLIP_EPSILON,
    ROUTING_EPSILON,
    InklingModelReference,
    _block_mix,
    _rms_norm,
)

_CONV_KINDS = {"k": 0, "v": 1, "attn": 2, "ffn": 3}

# Capture bisect switch: comma list of sites ("q", "rel") that use the
# fused tau-round kernel instead of mul + 2 casts.  Empty = baseline.
_TAU_SITES = os.environ.get("INK2_TAU_SITE", "")


class StaticDecodeAdapter:
    """Executor attention/MoE callables with static-shape state."""

    def __init__(
        self,
        port: InklingModelReference,
        max_len: int = 2048,
        layer_params=None,
        kv_q8_full: bool = False,
        q4k_experts: bool = False,
        num_sequences: int = 1,
    ):
        if port._device.type != "cuda":
            raise ValueError("StaticDecodeAdapter requires a CUDA port")
        if max_len <= 0:
            raise ValueError("max_len must be positive")
        if kv_q8_full and port._rounding_mode != "bf16":
            raise ValueError("kv_q8_full requires bf16 rounding mode")
        self._port = port
        self._kv_q8_full = bool(kv_q8_full)
        if int(num_sequences) < 1:
            raise ValueError("num_sequences must be >= 1")
        self._num_sequences = int(num_sequences)
        self._seq_index = 0
        # One KV/conv region per sequence: rows are laid out contiguously
        # (KV: max_len each, ring: slide_len each, conv history:
        # conv_taps-1 each) and ``_seq_index`` selects the active region.
        # num_sequences == 1 is bit-for-bit the previous layout.
        self._seq_positions = [0] * self._num_sequences
        # Optional executor params (dict[layer, LayerParams]); when
        # given, attn_q/k/v stacks source from params' transposed
        # qkv_weights instead of loading duplicate copies into the
        # port weight cache (values/dtypes identical in bf16 mode).
        self._layer_params = layer_params
        self._layout = port.layout
        layout = self._layout
        self._max_len = max_len
        self._num_slots = (
            layout.loop_start
            + layout.passes * (layout.loop_end - layout.loop_start)
            + (layout.layers - layout.loop_end)
        )
        device = port._device
        # KV storage: full-attention slots keep max_len entries; sliding
        # slots keep only the last `window` positions in a ring buffer
        # (40 of 48 visits) -- this is what makes 32k contexts fit:
        # ~1.2 GB total in bf16 vs 12.3 GB for naive fp32 full buffers.
        # BF16 mode stores KV in bf16 (values are bf16-exact there);
        # FP32 mode keeps fp32 storage.
        self._kv_dtype = (
            torch.bfloat16
            if port._rounding_mode == "bf16"
            else torch.float32
        )
        self._slide_len = int(layout.window)
        from loop.visit_index import visit_coordinate

        self._slot_is_sliding: list[bool] = []
        self._slot_subidx: list[int] = []
        n_full = n_slide = 0
        for slot in range(self._num_slots):
            layer_of_slot, _pass = visit_coordinate(slot)
            sliding = bool(layout.sliding[layer_of_slot])
            self._slot_is_sliding.append(sliding)
            if sliding:
                self._slot_subidx.append(n_slide)
                n_slide += 1
            else:
                self._slot_subidx.append(n_full)
                n_full += 1
        if self._kv_q8_full:
            # Full slots: Q8_0 quants + FP32 block scales (~18 KB per
            # token of context across all full visits vs 32 KB bf16),
            # which is what makes max_len=200k fit next to preload-all
            # experts.  Sliding slots stay bf16 (ring is constant-size).
            nb_store = (layout.head_dim + 31) // 32
            self._keys_full = None
            self._values_full = None
            self._keys_q8_full = torch.zeros(
                (max(n_full, 1), layout.kv_heads, self._num_sequences * max_len, layout.head_dim),
                device=device,
                dtype=torch.int8,
            )
            self._values_q8_full = torch.zeros_like(self._keys_q8_full)
            self._keys_q8_scale_full = torch.zeros(
                (max(n_full, 1), layout.kv_heads, self._num_sequences * max_len, nb_store),
                device=device,
                dtype=torch.float32,
            )
            self._values_q8_scale_full = torch.zeros_like(
                self._keys_q8_scale_full
            )
        else:
            self._keys_q8_full = None
            self._values_q8_full = None
            self._keys_q8_scale_full = None
            self._values_q8_scale_full = None
            self._keys_full = torch.zeros(
                (max(n_full, 1), layout.kv_heads, self._num_sequences * max_len, layout.head_dim),
                device=device,
                dtype=self._kv_dtype,
            )
            self._values_full = torch.zeros_like(self._keys_full)
        self._keys_slide = torch.zeros(
            (max(n_slide, 1), layout.kv_heads, self._num_sequences * self._slide_len, layout.head_dim),
            device=device,
            dtype=self._kv_dtype,
        )
        self._values_slide = torch.zeros_like(self._keys_slide)
        self._key_pos_slide = torch.full(
            (max(n_slide, 1), self._num_sequences * self._slide_len),
            -1_000_000_000,
            device=device,
            dtype=torch.int64,
        )
        self._key_pos_buf = torch.arange(max_len, device=device)
        self._rel_table_cache: dict = {}
        self._pos_buf = torch.zeros(1, device=device, dtype=torch.int64)
        self._conv_buf = torch.zeros(
            (
                self._num_slots,
                len(_CONV_KINDS),
                self._num_sequences * (layout.conv_taps - 1),
                layout.hidden,
            ),
            device=device,
            dtype=torch.float32,
        )
        self._position_counter = 0
        self._proj_stack_cache: dict = {}
        self._delta_buf: torch.Tensor | None = None
        self.last_ffn_out: torch.Tensor | None = None
        # Visible KV length for decode_attention (<= max_len).  Set by
        # GraphedAssembledDecoder per length bucket at capture time;
        # replay does not read this Python attribute.
        self.seq_len = max_len
        # Mixed-quant expert blocks, indexed by raw expert id (no
        # per-token gather -> capture-safe).  gate_up stays Q4_K; down is
        # kept in Q8_0 form (Q8_0 as-is, Q5_0 converted exactly).
        self._q4k_gu_layers: dict[int, tuple] = {}
        self._q8_dn_layers: dict[int, tuple] = {}
        if q4k_experts:
            self.preload_q4k_expert_blocks()

    # -- state management (host-side, outside capture) -------------------
    @property
    def position(self) -> int:
        return self._position_counter

    def set_position(self, position: int) -> None:
        self._position_counter = int(position)
        self._pos_buf.fill_(int(position))

    @property
    def _seq_base(self) -> int:
        return self._seq_index * self._max_len

    @property
    def _slide_base(self) -> int:
        return self._seq_index * self._slide_len

    @property
    def _conv_base(self) -> int:
        return self._seq_index * (self._layout.conv_taps - 1)

    def select_sequence(self, index: int) -> None:
        """Point the adapter (KV/conv regions and position) at one sequence.

        One token per call: the visit pipeline is unchanged (T=1) and each
        sequence owns a contiguous KV, ring and conv-history region.
        """
        if not 0 <= index < self._num_sequences:
            raise ValueError(
                f"sequence {index} out of range for {self._num_sequences}"
            )
        self._seq_positions[self._seq_index] = self._position_counter
        self._seq_index = int(index)
        self.set_position(self._seq_positions[index])

    def reset_region(self, index: int) -> None:
        """Zero one sequence's KV/ring/conv region and its position."""
        if not 0 <= index < self._num_sequences:
            raise ValueError(
                f"sequence {index} out of range for {self._num_sequences}"
            )
        base = index * self._max_len
        slide = index * self._slide_len
        taps = self._layout.conv_taps - 1
        conv = index * taps
        span = slice(base, base + self._max_len)
        if self._kv_q8_full:
            self._keys_q8_full[:, :, span].zero_()
            self._values_q8_full[:, :, span].zero_()
            self._keys_q8_scale_full[:, :, span].zero_()
            self._values_q8_scale_full[:, :, span].zero_()
        else:
            self._keys_full[:, :, span].zero_()
            self._values_full[:, :, span].zero_()
        ring = slice(slide, slide + self._slide_len)
        self._keys_slide[:, :, ring].zero_()
        self._values_slide[:, :, ring].zero_()
        self._key_pos_slide[:, ring].fill_(-1_000_000_000)
        self._conv_buf[:, :, conv : conv + taps].zero_()
        self._seq_positions[index] = 0

    def sequence_positions(self) -> list[int]:
        """Per-sequence next positions (the active one is atomic)."""
        positions = list(self._seq_positions)
        positions[self._seq_index] = self._position_counter
        return positions

    def set_sequence_positions(self, positions) -> None:
        """Overwrite all per-sequence positions (scheduler bookkeeping)."""
        if len(positions) != self._num_sequences:
            raise ValueError(
                f"need {self._num_sequences} positions, got {len(positions)}"
            )
        self._seq_positions = [int(p) for p in positions]
        self.set_position(self._seq_positions[self._seq_index])

    def reset_sequence(self) -> None:
        if self._kv_q8_full:
            self._keys_q8_full.zero_()
            self._values_q8_full.zero_()
            self._keys_q8_scale_full.zero_()
            self._values_q8_scale_full.zero_()
        else:
            self._keys_full.zero_()
            self._values_full.zero_()
        self._keys_slide.zero_()
        self._values_slide.zero_()
        self._key_pos_slide.fill_(-1_000_000_000)
        self._conv_buf.zero_()
        self.last_ffn_out = None
        self._seq_index = 0
        self._seq_positions = [0] * self._num_sequences
        self.set_position(0)

    def _kv_write(self, slot, keys, values, positions) -> None:
        """Write KV at absolute ``positions`` ([T] int64 tensor).

        ``keys``/``values``: [kv_heads, T, dim] in compute dtype.
        Sliding slots ring-wrap at ``pos % slide_len`` and record the
        absolute position per entry; full slots write linearly.
        """
        sub = self._slot_subidx[slot]
        if self._slot_is_sliding[slot]:
            idx = positions % self._slide_len
            region = slice(self._slide_base, self._slide_base + self._slide_len)
            self._keys_slide[sub][:, region].index_copy_(
                1, idx, keys.to(self._kv_dtype)
            )
            self._values_slide[sub][:, region].index_copy_(
                1, idx, values.to(self._kv_dtype)
            )
            self._key_pos_slide[sub][region].index_copy_(0, idx, positions)
        elif self._kv_q8_full:
            abs_positions = positions + self._seq_base
            quantize_kv(
                keys, abs_positions,
                self._keys_q8_full[sub], self._keys_q8_scale_full[sub],
            )
            quantize_kv(
                values, abs_positions,
                self._values_q8_full[sub], self._values_q8_scale_full[sub],
            )
        else:
            abs_positions = positions + self._seq_base
            self._keys_full[sub].index_copy_(
                1, abs_positions, keys.to(self._kv_dtype)
            )
            self._values_full[sub].index_copy_(
                1, abs_positions, values.to(self._kv_dtype)
            )

    def _kv_views(self, slot):
        """(keys, values, key_positions, key_scales, value_scales).

        Scales are None unless full slots use Q8_0 storage, in
        which case keys/values are the int8 quants.
        """
        sub = self._slot_subidx[slot]
        if self._slot_is_sliding[slot]:
            region = slice(self._slide_base, self._slide_base + self._slide_len)
            return (
                self._keys_slide[sub][:, region],
                self._values_slide[sub][:, region],
                self._key_pos_slide[sub][region],
                None,
                None,
            )
        base = self._seq_base
        span = slice(base, base + self.seq_len)
        if self._kv_q8_full:
            return (
                self._keys_q8_full[sub][:, span, :],
                self._values_q8_full[sub][:, span, :],
                self._key_pos_buf[: self.seq_len],
                self._keys_q8_scale_full[sub][:, span, :],
                self._values_q8_scale_full[sub][:, span, :],
            )
        return (
            self._keys_full[sub][:, span, :],
            self._values_full[sub][:, span, :],
            self._key_pos_buf[: self.seq_len],
            None,
            None,
        )

    def _rel_table(self, layer):
        table = self._port._layer_weight(layer, "attn_rel_bias")
        if self._kv_dtype == torch.bfloat16:
            cached = self._rel_table_cache.get(layer)
            if cached is None:
                cached = table.to(torch.bfloat16).contiguous()
                self._rel_table_cache[layer] = cached
            return cached
        return table

    def load_state_from_port(self, port: InklingModelReference) -> None:
        """Copy a monolithic port's KV/conv state into static buffers.

        Port slots are *execution-order* indices; adapter buffers are
        indexed by *logical* visit_index (see loop.visit_index), so
        entries are remapped through the execution schedule.
        """
        from loop.visit_index import iter_execution_schedule

        slot_map = {
            pos: visit.visit_index
            for pos, visit in enumerate(iter_execution_schedule())
        }
        self.reset_sequence()
        for mono_slot, (positions, keys, values) in port._kv.items():
            slot = slot_map.get(mono_slot)
            if slot is None:
                continue
            self._kv_write(
                slot, keys.float(), values.float(), positions.to(torch.int64)
            )
        for (mono_slot, name), hist in port._conv_hist.items():
            kind = _CONV_KINDS.get(name)
            slot = slot_map.get(mono_slot)
            if kind is None or slot is None:
                continue
            channels = hist.shape[-1]
            self._conv_buf[
                slot,
                kind,
                self._conv_base : self._conv_base + hist.shape[0],
                :channels,
            ].copy_(hist.float())
        self.set_position(port._position)

    def _stack_source(self, layer, name):
        """Weight tensor for stacking: executor params' transposed
        qkv_weights view when available (bf16 mode), else the port
        weight cache.  Values are identical either way (elementwise
        cast from the same dequantized FP32 loader tensor)."""
        if self._layer_params is not None and name in (
            "attn_q",
            "attn_k",
            "attn_v",
        ):
            idx = ("attn_q", "attn_k", "attn_v").index(name)
            tensor = self._layer_params[layer].qkv_weights[idx].T
            if tensor.dtype == torch.bfloat16:
                return tensor
        return self._port._layer_weight(layer, name)

    def _stack_width(self, layer, name):
        return self._stack_source(layer, name).shape[0]

    def _stacked_weights(self, layer, names):
        """Cached row-stacked projection weights for ``names``."""
        key = (layer, tuple(names))
        stacked = self._proj_stack_cache.get(key)
        if stacked is None:
            stacked = torch.cat(
                [self._stack_source(layer, name) for name in names],
                dim=0,
            ).contiguous()
            self._proj_stack_cache[key] = stacked
        return stacked

    def _kv_stacked_weights(self, layer):
        """Cached [2, kv_width, D] stack of attn_k / attn_v weights."""
        stacked = self._proj_stack_cache.get((layer, "kv"))
        if stacked is None:
            stacked = torch.stack(
                [
                    self._stack_source(layer, "attn_k"),
                    self._stack_source(layer, "attn_v"),
                ]
            ).contiguous()
            self._proj_stack_cache[(layer, "kv")] = stacked
        return stacked

    def _bmm_r(self, x2, wstack):
        """Batched ``_proj_r`` for stacked k/v weights: x2 [2, ..., D]."""
        if wstack.dtype == torch.bfloat16:
            return torch.bmm(
                x2.to(torch.bfloat16), wstack.transpose(1, 2)
            ).float()
        return torch.bmm(x2, wstack.transpose(1, 2))

    def _proj_r(self, x, weight):
        """``_round(_proj(x, W))`` with the redundant cast pair elided.

        In bf16 mode the listed weights are BF16: ``_proj`` already
        returns BF16-valued FP32 (matmul in BF16, cast out), so the
        following ``_round`` (to(bf16).float()) is value-identity and
        only launches cast kernels.  Composition is bit-identical.
        """
        if weight.dtype == torch.bfloat16:
            return (x.to(torch.bfloat16) @ weight.T).float()
        return self._port._round(self._port._proj(x, weight))

    # -- static short convolution (mirrors port._short_conv) ----------
    def _out_proj_t(self, layer: int) -> torch.Tensor:
        """Cached BF16 attention-output projection, [out, in] layout.

        ``_layer_weight`` already returns [out, in] (2304 x 3072) --
        exactly what the warp GEMV reads; no transpose.
        """
        cached = self._proj_stack_cache.get((layer, "attn_output_t"))
        if cached is None:
            cached = self._port._layer_weight(
                layer, "attn_output"
            ).contiguous().to(torch.bfloat16)
            self._proj_stack_cache[(layer, "attn_output_t")] = cached
        return cached

    def _short_conv_static(self, slot, name, x, taps, dynamic=None,
                           residual=None, delta_out=None):
        port = self._port
        channels = x.shape[-1]
        hist = self._conv_buf[
            slot,
            _CONV_KINDS[name],
            self._conv_base : self._conv_base + (self._layout.conv_taps - 1),
            :channels,
        ]
        if dynamic is not None and dynamic.ndim == 2:
            dynamic = dynamic.unsqueeze(0)
        out = short_conv_fused(
            x.unsqueeze(0),
            hist,
            taps,
            dynamic,
            round_bf16=(port._rounding_mode == "bf16"),
            residual=residual,
            delta_out=delta_out,
        )
        return out[0]

    # -- static attention core (mirrors port._attention_core) ----------
    def _attention_static(self, slot, layer, inputs, exec_q=None):
        port = self._port
        layout = self._layout
        eps = layout.norm_eps
        sliding = layout.sliding[layer]
        heads, kv_heads, dim = layout.heads, layout.kv_heads, layout.head_dim
        q_in, k_in, v_in = inputs

        if sliding:
            tau = 1.0
        else:
            tau = 1.0 + layout.log_scale_alpha * torch.log(
                torch.clamp(
                    (self._pos_buf.float() + 1) / layout.log_scale_floor,
                    min=1.0,
                )
            )

        # Fused projections: sliding layers share one input stream, so
        # rel/gate/k/v (and q when not reused) come from one GEMM;
        # full layers use a q-stack GEMM plus a batched k/v GEMM.
        # Sink (FP32 weights) and dynamic conv projections stay separate.
        def _split(fused, names):
            segments = {}
            offset = 0
            for name in names:
                width = self._stack_width(layer, name)
                segments[name] = fused[..., offset : offset + width]
                offset += width
            return segments

        if sliding:
            names = (["attn_q"] if exec_q is None else []) + [
                "attn_rel",
                "attn_gate",
                "attn_k",
                "attn_v",
            ]
            fused = self._proj_r(q_in, self._stacked_weights(layer, names))
            segments = _split(fused, names)
            projected_by_kind = {
                "k": segments["attn_k"],
                "v": segments["attn_v"],
            }
        else:
            q_names = (["attn_q"] if exec_q is None else []) + [
                "attn_rel",
                "attn_gate",
            ]
            fused_q = self._proj_r(
                q_in, self._stacked_weights(layer, q_names)
            )
            segments = _split(fused_q, q_names)
            kv_out = self._bmm_r(
                torch.stack([k_in, v_in]).unsqueeze(1),
                self._kv_stacked_weights(layer),
            ).squeeze(1)
            projected_by_kind = {"k": kv_out[0], "v": kv_out[1]}

        out_bf16 = self._kv_dtype == torch.bfloat16
        if exec_q is not None:
            # Reuse the executor's fused-QKV q projection (identical to
            # the port's _proj output pre-attn_q_clip; verified maxdiff
            # 3e-5).  Apply the learned per-element scale + clip + tau
            # here.  Note the fused epilogue already clipped once; when
            # neither clip is active (head norms typically ~11 < 22.6)
            # this is exact.
            q_src = exec_q * port._layer_weight(layer, "attn_q_clip")
        else:
            q_src = (
                segments["attn_q"].view(heads, dim)
                * port._layer_weight(layer, "attn_q_clip")
            )
        q_raw = l2_clip(
            q_src,
            layout.qk_clip,
            CLIP_EPSILON,
            out_bf16=sliding and out_bf16,
        )
        if sliding:
            # Sliding layers: tau is exactly 1, so the rounding point
            # and the consumer's bf16 cast collapse into one cast
            # (already done by the fused clip kernel when out_bf16).
            q = q_raw if out_bf16 else self._round_bf16(q_raw)
        else:
            q = port._round(q_raw)
            if "q" in _TAU_SITES:
                q = tau_round(q, tau, out=q)
                q = q.to(self._kv_dtype)
            else:
                q = self._round_bf16(q * tau)

        rel_raw = l2_clip(
            segments["attn_rel"].view(heads, layout.relative_length)
            * port._layer_weight(layer, "attn_rel_clip"),
            layout.relative_clip,
            CLIP_EPSILON,
            out_bf16=sliding and out_bf16,
        )
        if sliding:
            rel = rel_raw if out_bf16 else self._round_bf16(rel_raw)
        else:
            rel = port._round(rel_raw)
            if "rel" in _TAU_SITES:
                rel = tau_round(rel, tau, out=rel)
                rel = rel.to(self._kv_dtype)
            else:
                rel = self._round_bf16(rel * tau)

        sink = self._round_bf16(
            port._layer_weight(layer, "attn_sink_proj") @ q_in
        )
        gate = segments["attn_gate"]

        convolved = []
        for x_in, kind in ((k_in, "k"), (v_in, "v")):
            projected = projected_by_kind[kind]
            dynamic = None
            if not sliding:
                dynamic = port._round(
                    port._layer_weight(layer, f"attn_{kind}_conv_proj") @ x_in
                ).view(kv_heads, layout.conv_taps)
            conv_out = self._short_conv_static(
                slot,
                kind,
                projected,
                port._layer_weight(layer, f"attn_{kind}_conv"),
                dynamic,
            )
            convolved.append(conv_out.view(kv_heads, dim))
        k = l2_clip(
            convolved[0], layout.qk_clip, CLIP_EPSILON, out_bf16=out_bf16
        )
        v = rms_norm(convolved[1], eps, out_bf16=out_bf16)

        # Static KV write at the current position (tensor-indexed).
        self._kv_write(slot, k.unsqueeze(1), v.unsqueeze(1), self._pos_buf)
        (
            kv_keys,
            kv_values,
            kv_positions,
            kv_key_scales,
            kv_value_scales,
        ) = self._kv_views(slot)

        context = decode_attention(
            q.unsqueeze(0).to(self._kv_dtype),
            kv_keys,
            kv_values,
            rel.unsqueeze(0).to(self._kv_dtype),
            self._rel_table(layer),
            sink.unsqueeze(0).to(self._kv_dtype),
            self._pos_buf,
            kv_positions,
            sliding=sliding,
            window=layout.window,
            rounding=port._rounding_mode,
            window_skip=not sliding,
            key_scales=kv_key_scales,
            value_scales=kv_value_scales,
        )[0]

        gated_cu = None
        if cuda_gemv_available():
            # The CUDA kernel wants FP32 operands; skip the casts (two
            # extra kernels per visit) when it is not built.
            gated_cu = bf16_gemv_gated(
                context.reshape(heads * dim).float(),
                gate.float(),
                self._out_proj_t(layer),
            )
        if gated_cu is not None:
            attn_projected = gated_cu[0]
        else:
            # Gate + output projection in one kernel: the sigmoid and the
            # bf16 rounding point are applied while the projection loads
            # its input, so the gated vector never round-trips through
            # HBM (bit-identical to gate_scale_round + bf16 matmul).
            attn_projected = gate_out_projection(
                context.reshape(-1),
                gate.reshape(-1),
                port._layer_weight(layer, "attn_output"),
            )
        return self._short_conv_static(
            slot,
            "attn",
            attn_projected,
            port._layer_weight(layer, "attn_post_conv"),
        )

    # -- executor callables --------------------------------------------
    def attention_fn(self, visit, inputs):
        if inputs.input_qkv is None:
            raise ValueError("adapter requires AttentionInputs.input_qkv")
        if inputs.input_qkv.shape[0] != 1:
            raise ValueError("StaticDecodeAdapter is single-token (T=1)")
        if visit.visit_index >= self._num_slots:
            raise ValueError(f"visit_index {visit.visit_index} out of range")
        stream_inputs = tuple(
            inputs.input_qkv[0, s].float() for s in range(3)
        )
        exec_q = (
            None
            if inputs.q is None
            else inputs.q[0].float()
        )
        out = self._attention_static(
            visit.visit_index, visit.layer_idx, stream_inputs, exec_q=exec_q
        )
        return out.unsqueeze(0).to(inputs.current_mix.dtype)

    def _round_bf16(self, x: torch.Tensor) -> torch.Tensor:
        """The bf16 rounding point, returning bf16 directly (one cast).

        ``port._round`` materialises bf16 values in FP32; when the next
        consumer is a bf16 kernel the FP32 copy is a wasted kernel.
        """
        if self._port._rounding_mode == "bf16":
            return x.to(torch.bfloat16)
        return x

    def preload_q4k_expert_blocks(
        self, layers: list[int] | None = None
    ) -> None:
        """Resident mixed-quant expert blocks for decode (capture-safe).

        ``ffn_gate_up_exps`` stays Q4_K (the dominant weight stream);
        ``ffn_down_exps`` is put in Q8_0 form -- Q8_0 tensors as-is,
        Q5_0 converted exactly (``q5 * d`` is ``int8 * fp16``).  Blocks
        are indexed by the raw expert id, so the decode graph needs no
        per-token gather or allocation.  ``layers`` limits the preload
        (default: every layer).
        """
        port = self._port
        loader = port._loader
        device = port._device
        num_experts = self._layout.experts
        for layer in range(self._layout.layers):
            if layers is not None and layer not in layers:
                continue
            gu_name = f"blk.{layer}.ffn_gate_up_exps.weight"
            if loader.tensor_type_id(gu_name) == 12:
                parts: list[list[torch.Tensor]] = [[] for _ in range(5)]
                for e in range(num_experts):
                    for acc, part in zip(
                        parts, loader.q4k_expert_blocks(gu_name, e)
                    ):
                        acc.append(part)
                self._q4k_gu_layers[layer] = tuple(
                    torch.stack(p).to(device) for p in parts
                )
            dn_name = f"blk.{layer}.ffn_down_exps.weight"
            dn_type = loader.tensor_type_id(dn_name)
            if dn_type == 8:
                scales, quants = loader.q8_matrix(dn_name, 0, num_experts)
                _, rows, cols = loader.tensor_shape(dn_name)
                blocks = cols // 32
                self._q8_dn_layers[layer] = (
                    scales.reshape(num_experts, rows, blocks).to(device),
                    quants.reshape(num_experts, rows, blocks, 32).to(device),
                )
            elif dn_type == 6:
                scale_parts, quant_parts = [], []
                for e in range(num_experts):
                    s, q = loader.q5_0_expert_blocks_as_q8(dn_name, e)
                    scale_parts.append(s)
                    quant_parts.append(q)
                self._q8_dn_layers[layer] = (
                    torch.stack(scale_parts).to(device),
                    torch.stack(quant_parts).to(device),
                )

    def _moe_decode_static(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        """Single-token MoE with fused activation + weighted down epilogue.

        Mirrors ``InklingModelReference._moe_cuda_single`` (the oracle)
        exactly in semantics -- same router/topk, same rounding points --
        but replaces the torch elementwise chains with the fused
        activation kernel and folds the down GEMM's per-slot round and
        routing-weight multiply into its epilogue.  The slot sum and the
        final round stay in torch (the sum's reduction order is the
        only difference, within bf16 rounding tolerance).
        """
        port = self._port
        layout = port.layout
        router = port._layer_weight(layer, "ffn_gate_inp")
        bias = port._weight(f"blk.{layer}.exp_probs_b.bias")
        # Router stays FP32: its weights are FP32 by design and a
        # BF16 warp GEMV here changes expert selection (measured
        # 28-logit divergence), so the bf16 CUDA kernel is NOT used.
        biased, scores = router_scores(router @ x, bias)
        chosen = torch.topk(biased, layout.experts_per_token).indices
        weights = router_weights(
            scores, chosen, ROUTING_EPSILON, layout.route_scale
        )

        gu_type = port._loader.tensor_type_id(
            f"blk.{layer}.ffn_gate_up_exps.weight"
        )
        resident_dn = None
        if gu_type == 12:
            # Q4_K gate_up (mixed-quant checkpoint): resident blocks
            # indexed by raw expert id -- no gather, no allocation,
            # capture-safe.
            gu = self._q4k_gu_layers.get(layer)
            resident_dn = self._q8_dn_layers.get(layer)
            if gu is None or resident_dn is None:
                raise RuntimeError(
                    "Q4_K expert weights need resident blocks: build "
                    "StaticDecodeAdapter(q4k_experts=True)"
                )
            gate_up = q4k_grouped_expert_gemm_static(
                x.unsqueeze(0), chosen.unsqueeze(0), *gu
            )[0]
            down_ids = chosen.reshape(-1, 1)
        else:
            layer_cached = port._q8_layer_cache.get(layer)
            if layer_cached is not None:
                port._q8_layer_cache.move_to_end(layer)
                port._q8_cache_stats["hits"] += int(chosen.numel())
                gu_scales, gu_quants, dn_scales, dn_quants = layer_cached
                gate_up_ids = chosen.unsqueeze(0)
                down_ids = chosen.reshape(-1, 1)
            else:
                present = torch.unique(chosen, sorted=True)
                compact_ids = torch.searchsorted(present, chosen)
                blocks_by_expert = {
                    int(e): port._get_expert_blocks(layer, int(e))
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

            gate_up = None
            gate_up_cu = q8_gemv_cuda(
                x.unsqueeze(0),
                gu_scales,
                gu_quants,
                gate_up_ids.reshape(-1),
                stride_x_row=0,
            )
            if gate_up_cu is not None:
                gate_up = gate_up_cu
            else:
                gate_up = q8_grouped_expert_gemm_static(
                    x.unsqueeze(0), gate_up_ids, gu_scales, gu_quants
                )[0]
        gate_up = port._round(gate_up)
        activation = moe_activation(
            gate_up,
            layout.gate_softcap,
            layout.up_softcap,
            round_bf16=(port._rounding_mode == "bf16"),
        )
        if resident_dn is not None:
            down_out = q8_grouped_expert_gemm_static(
                activation,
                down_ids,
                resident_dn[0],
                resident_dn[1],
                row_weights=weights,
                round_bf16=(port._rounding_mode == "bf16"),
            ).reshape(-1, layout.hidden)
        else:
            down_out = None
            down_cu = q8_gemv_cuda(
                activation,
                dn_scales,
                dn_quants,
                down_ids.reshape(-1),
                stride_x_row=activation.stride(0),
                row_weights=weights,
                round_bf16=(port._rounding_mode == "bf16"),
            )
            if down_cu is not None:
                down_out = down_cu
            else:
                down_out = q8_grouped_expert_gemm_static(
                    activation,
                    down_ids,
                    dn_scales,
                    dn_quants,
                    row_weights=weights,
                    round_bf16=(port._rounding_mode == "bf16"),
                ).reshape(-1, layout.hidden)
        return port._round(down_out.sum(dim=0))

    def moe_fn(self, visit, inputs):
        port = self._port
        if inputs.moe_input.shape[0] != 1:
            raise ValueError("StaticDecodeAdapter is single-token (T=1)")
        moe_out = self._moe_decode_static(
            visit.layer_idx, inputs.moe_input[0].float()
        )
        residual = None
        if port._rounding_mode == "bf16":
            residual = inputs.current_sources[:, -1].float()
            if self._delta_buf is None:
                self._delta_buf = torch.empty_like(residual)
        ffn_out = self._short_conv_static(
            visit.visit_index,
            "ffn",
            moe_out,
            port._layer_weight(visit.layer_idx, "ffn_post_conv"),
            residual=residual,
            delta_out=self._delta_buf,
        )
        self.last_ffn_out = ffn_out
        if residual is not None:
            # The conv kernel wrote bf16_round(ffn_out + residual)
            # - residual in the same launch (cached buffer: no
            # capture-time allocation).
            delta = self._delta_buf
        else:
            delta = ffn_out.unsqueeze(0)
        if visit.visit_index == self._num_slots - 1:
            self._position_counter += 1
        return delta.to(inputs.moe_input.dtype)


def _load_bf16_head(port: InklingModelReference) -> torch.Tensor:
    """Shared BF16 output head (chunked load, cached on the port)."""
    weight = port._device_cache.get("output.weight.bf16")
    if weight is None:
        vocab = port.layout.vocabulary
        weight = torch.empty(
            (vocab, port.layout.hidden),
            device=port._device,
            dtype=torch.bfloat16,
        )
        for start in range(0, vocab, 16384):
            stop = min(start + 16384, vocab)
            weight[start:stop].copy_(
                port._loader.tensor_outer_slice(
                    "output.weight", start, stop
                ).to(dtype=torch.bfloat16)
            )
        weight = weight.contiguous()
        port._device_cache["output.weight.bf16"] = weight
    return weight


# Q8 head GEMV at T=1: measured 0.331 ms vs 0.611 ms for the bf16
# cuBLAS GEMV (see kernels/q8_head.py).  The bf16 head remains the
# fallback and the T>1 path.
_USE_Q8_HEAD = True


def _q8_head_available(port: InklingModelReference) -> bool:
    """Q8 head kernel only when output.weight is Q8_0 (else BF16 head)."""
    return _USE_Q8_HEAD and port._loader.tensor_type_id("output.weight") == 8


def _q6k_head_available(port: InklingModelReference) -> bool:
    """Q6_K head kernel when output.weight is Q6_K (the Q4_K_M mix)."""
    return port._loader.tensor_type_id("output.weight") == 14


def _load_q6k_head(port: InklingModelReference):
    """Repacked Q6_K head blocks on device (cached on the port)."""
    cached = port._device_cache.get("output.weight.q6k")
    if cached is None:
        qv, s = port._loader.q6k_head_blocks(
            "output.weight", 0, port.layout.vocabulary
        )
        cached = (qv.cuda(), s.cuda())
        port._device_cache["output.weight.q6k"] = cached
    return cached


def _load_q8_head(port: InklingModelReference):
    """Native Q8_0 head blocks on device (cached on the port)."""
    cached = port._device_cache.get("output.weight.q8")
    if cached is None:
        vocab = port.layout.vocabulary
        scales_cpu, quants_cpu = port._loader.q8_matrix(
            "output.weight", 0, vocab
        )
        cached = (scales_cpu.cuda(), quants_cpu.cuda())
        port._device_cache["output.weight.q8"] = cached
    return cached


def _logits_bf16(port: InklingModelReference, final: torch.Tensor) -> torch.Tensor:
    """Softcapped logits for one row (in-graph path)."""
    normed = port._round(
        _rms_norm(
            final, port._weight("output_norm.weight"), port.layout.norm_eps
        )
    )
    if _q8_head_available(port):
        scales, quants = _load_q8_head(port)
        logits = q8_head_gemv(normed, scales, quants)
    elif _q6k_head_available(port):
        qv, s = _load_q6k_head(port)
        logits = q6k_head_gemv(normed, qv, s)
    else:
        weight = _load_bf16_head(port)
        logits = (normed.to(torch.bfloat16) @ weight.T).float()
    return torch.tanh(logits / port.layout.logit_softcap) * port.layout.logit_softcap


class GraphedAssembledDecoder:
    """One CUDA Graph of the full executor schedule with real compute.

    ``decode_token`` replays the graph for one token (position set from
    the adapter counter, embedding copied into the static ``v0``).  With
    ``include_logits`` (default) the final mix + softcapped logits are
    computed inside the captured graph into a static buffer; otherwise
    they are computed eagerly from the replayed bank state.
    """

    def __init__(
        self,
        executor,
        adapter: StaticDecodeAdapter,
        port: InklingModelReference,
        v0: torch.Tensor,
        load_state_from: InklingModelReference | None = None,
        buckets: tuple[int, ...] = (4096,),
        include_logits: bool = True,
    ):
        self._adapter = adapter
        self._port = port
        self._executor = executor
        self._include_logits = include_logits
        max_len = adapter._max_len
        chosen = sorted({b for b in buckets if 0 < b <= max_len} | {max_len})
        self._buckets = tuple(chosen)
        self._v0_static = v0.detach().clone()
        self._logits_buf = (
            torch.empty(
                port.layout.vocabulary,
                device=port._device,
                dtype=torch.float32,
            )
            if include_logits
            else None
        )
        # Build one graph per length bucket (all share the adapter's KV
        # storage; smaller buckets capture shorter decode_attention
        # scans).  Capture warmups pollute adapter buffers/counters;
        # reset (and optionally transfer state) after all builds.
        # Keep each graph's captured ffn_out tensor reference: Python
        # moe_fn does not re-run on replay, so these pool tensors are
        # the per-graph replay outputs.
        self._graphs: dict[int, tuple] = {}
        # Device token feedback: the embedding gather, the argmax and the
        # position increment are captured in the graph, so a greedy loop can
        # replay without a host sync per token.
        self._tok_buf = torch.zeros(1, dtype=torch.int64, device=port._device)
        port._embedding_matrix_device()  # load before capture (1.9 s, 1.85 GB)
        for bucket in chosen:
            self._graphs[bucket] = self._capture_bucket(bucket)
        adapter.seq_len = max_len
        adapter.reset_sequence()
        if load_state_from is not None:
            adapter.load_state_from_port(load_state_from)
        self._next_position = adapter.position

    def _capture_bucket(self, bucket: int):
        adapter = self._adapter
        port = self._port
        adapter.seq_len = bucket
        for _ in range(2):
            self._executor.run_full_schedule(
                self._v0_static,
                use_static_bank=True,
                retain_records=False,
            )
        torch.cuda.synchronize()
        port._weight("token_embd_norm.weight")
        if self._include_logits:
            # Pre-cache logits weights on device (first-use CPU->GPU
            # copies are illegal during capture).  The head is the
            # shared BF16 copy (0.9 GB) loaded in slices.
            port._weight("output_res_query.weight")
            port._weight("output_norm.weight")
            # First-use host->device copies are illegal during capture.
            if _q8_head_available(port):
                _load_q8_head(port)
            elif _q6k_head_available(port):
                _load_q6k_head(port)
            else:
                _load_bf16_head(port)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            # Embedding for the token in _tok_buf (device gather + norm +
            # bf16 round), exactly embedding_row_normed_device.
            embed_row = port._embedding_matrix_device()[self._tok_buf]
            self._v0_static.copy_(
                port._round(
                    _rms_norm(
                        embed_row,
                        port._weight("token_embd_norm.weight"),
                        port.layout.norm_eps,
                    )
                ).to(torch.bfloat16)
            )
            records, bank = self._executor.run_full_schedule(
                self._v0_static, use_static_bank=True, retain_records=True
            )
            if self._include_logits:
                final_hidden = (
                    records[-1].moe.current_sources[0, -1].float()
                    + adapter.last_ffn_out
                )
                stack = [
                    bank.v0[0],
                    *[b[0] for b in bank.completed_blocks[:3]],
                ]
                final_mix = _block_mix(
                    stack,
                    final_hidden,
                    port._weight("output_res_query.weight").reshape(1, -1),
                    port.layout.norm_eps,
                )[0]
                self._logits_buf.copy_(_logits_bf16(port, final_mix))
                # Greedy token feedback and position advance, both on device.
                self._tok_buf.copy_(self._logits_buf.argmax().to(torch.int64))
                adapter._pos_buf += 1
        return graph, adapter.last_ffn_out, records, bank

    def sync_to_adapter(self) -> None:
        """Adopt the adapter's current position (e.g. after a graphed
        prefill on the same adapter advanced it past a prompt)."""
        self._next_position = self._adapter.position

    def _bucket_for(self, position: int) -> int:
        for bucket in self._buckets:
            if bucket > position:
                return bucket
        raise ValueError(
            f"position {position} exceeds max_len {self._buckets[-1]}"
        )

    def decode_token(self, token_id: int) -> torch.Tensor:
        bucket = self._bucket_for(self._next_position)
        self._adapter.set_position(self._next_position)
        graph, ffn_ref, records, bank = self._graphs[bucket]
        self._adapter.last_ffn_out = ffn_ref
        self._tok_buf.fill_(token_id)
        graph.replay()
        self._next_position += 1
        if self._include_logits:
            return self._logits_buf.clone()
        final_hidden = (
            records[-1].moe.current_sources[0, -1].float()
            + self._adapter.last_ffn_out
        )
        stack = [bank.v0[0], *[b[0] for b in bank.completed_blocks[:3]]]
        final_mix = _block_mix(
            stack,
            final_hidden,
            self._port._weight("output_res_query.weight").reshape(1, -1),
            self._port.layout.norm_eps,
        )[0]
        return self._port._logits_from_final(final_mix)

    def decode_greedy_steps(self, num_steps: int) -> int:
        """Replay ``num_steps`` greedy steps with no per-token host sync.

        The graph carries the token feedback (argmax -> embedding gather)
        and the position advance, so the host only synchronises once at
        the end.  Returns the final token.
        """
        if not self._include_logits:
            raise ValueError("greedy steps require include_logits")
        if num_steps < 1:
            raise ValueError("num_steps must be >= 1")
        self._adapter.set_position(self._next_position)
        for i in range(num_steps):
            bucket = self._bucket_for(self._next_position + i)
            self._graphs[bucket][0].replay()
        self._next_position += num_steps
        self._adapter._position_counter = self._next_position
        return int(self._tok_buf.item())


__all__ = ["StaticDecodeAdapter", "GraphedAssembledDecoder"]

