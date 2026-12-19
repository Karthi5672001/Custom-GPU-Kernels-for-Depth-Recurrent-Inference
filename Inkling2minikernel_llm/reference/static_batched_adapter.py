"""Static-buffer batched (prefill) adapter + graphed prefill driver.

``StaticBatchedAdapter`` extends ``StaticDecodeAdapter`` with a
batched (chunk) attention/MoE path using the same preallocated KV /
conv buffers: chunk KV writes via ``index_copy_`` at a host-filled
position buffer, ``prefill_attention`` kernels, and the capturable
grouped Q8 GEMM for expert projections.  ``GraphedBatchedPrefill``
captures one executor schedule graph per chunk size and replays
chunks over a token sequence.  The monolithic port remains the
oracle; this path is validated against ``port.prefill``.
"""

from __future__ import annotations

import torch

from kernels.decode_attention import decode_attention
from kernels.kv_q8 import quantize_kv
from kernels.moe_activation import moe_activation
from kernels.prefill_attention import prefill_attention
from kernels.q8_grouped_gemm import (
    q8_grouped_expert_gemm_capturable,
    q8_grouped_expert_gemm_capturable_weighted_sum,
)
from kernels.q4k_grouped_gemm import q4k_grouped_expert_gemm_capturable
from kernels.short_conv import short_conv_fused
from reference.model_reference import (
    ROUTING_EPSILON,
    InklingModelReference,
    _l2_clip,
    _unweighted_norm,
)
from reference.static_decode_adapter import StaticDecodeAdapter, _CONV_KINDS


class StaticBatchedAdapter(StaticDecodeAdapter):
    """Single-token path inherited; batched path added here."""

    def __init__(
        self,
        port: InklingModelReference,
        max_len: int = 2048,
        max_chunk: int = 512,
        layer_params=None,
        kv_q8_full: bool = False,
        q4k_experts: bool = False,
        num_sequences: int = 1,
    ):
        super().__init__(
            port,
            max_len=max_len,
            layer_params=layer_params,
            kv_q8_full=kv_q8_full,
            q4k_experts=q4k_experts,
            num_sequences=num_sequences,
        )
        if max_chunk <= 0:
            raise ValueError("max_chunk must be positive")
        self._max_chunk = max_chunk
        self._pos_chunk_buf = torch.zeros(
            max_chunk, device=port._device, dtype=torch.int64
        )
        self._batch_count = None
        # Per-region key positions for batched decode (region b owns rows
        # [b*max_len, (b+1)*max_len) with positions 0..max_len-1).
        self._key_pos_batched = (
            torch.arange(self._num_sequences * max_len, device=port._device)
            % max_len
        )
        self._kv_lens_full = torch.full(
            (self._num_sequences,), max_len, device=port._device,
            dtype=torch.int64,
        )
        self._kv_lens_slide = torch.full(
            (self._num_sequences,), self._slide_len, device=port._device,
            dtype=torch.int64,
        )

    def set_chunk_position(self, start: int, count: int) -> None:
        """Host-side: fill chunk positions [start, start+count)."""
        if count > self._max_chunk:
            raise ValueError(
                f"chunk count {count} exceeds max_chunk {self._max_chunk}"
            )
        positions = torch.arange(
            start, start + count, device=self._port._device
        )
        self._pos_chunk_buf[:count].copy_(positions)
        self._position_counter = start + count
        self._pos_buf.fill_(start + count)

    def set_batch_positions(self, positions: torch.Tensor) -> None:
        """Per-token positions for the next batched call (decode: [B])."""
        count = positions.numel()
        if count > self._max_chunk:
            raise ValueError(
                f"batch of {count} exceeds max_chunk {self._max_chunk}"
            )
        self._pos_chunk_buf[:count].copy_(positions.to(torch.int64))

    def set_batched_decode(self, count: int | None) -> None:
        """Enable batched decode for the next call: token i is sequence i.

        Needs ``num_sequences >= count`` and per-token positions
        (``set_batch_positions``).  ``None`` restores the prefill path.
        """
        if count is not None:
            count = int(count)
            if not 1 <= count <= self._num_sequences:
                raise ValueError(
                    f"batch of {count} needs num_sequences >= {count}"
                )
        self._batch_count = count

    def _batch_offsets(self, sliding: bool) -> torch.Tensor:
        step = self._slide_len if sliding else self._max_len
        return (
            torch.arange(self._batch_count, dtype=torch.int64, device=self._port._device)
            * step
        )

    def _kv_write_batched(self, slot, keys, values, positions) -> None:
        """One region per token: keys/values [kv_heads, T, dim], T positions."""
        sub = self._slot_subidx[slot]
        count = positions.numel()
        if self._slot_is_sliding[slot]:
            for t in range(count):
                region = slice(t * self._slide_len, (t + 1) * self._slide_len)
                idx = positions[t : t + 1] % self._slide_len
                self._keys_slide[sub][:, region].index_copy_(
                    1, idx, keys[:, t : t + 1].to(self._kv_dtype)
                )
                self._values_slide[sub][:, region].index_copy_(
                    1, idx, values[:, t : t + 1].to(self._kv_dtype)
                )
                self._key_pos_slide[sub][region].index_copy_(
                    0, idx, positions[t : t + 1]
                )
        elif self._kv_q8_full:
            quantize_kv(
                keys, positions,
                self._keys_q8_full[sub], self._keys_q8_scale_full[sub],
                kv_offsets=self._batch_offsets(sliding=False),
            )
            quantize_kv(
                values, positions,
                self._values_q8_full[sub], self._values_q8_scale_full[sub],
                kv_offsets=self._batch_offsets(sliding=False),
            )
        else:
            for t in range(count):
                region = slice(t * self._max_len, (t + 1) * self._max_len)
                pos = positions[t : t + 1]
                self._keys_full[sub][:, region].index_copy_(
                    1, pos, keys[:, t : t + 1].to(self._kv_dtype)
                )
                self._values_full[sub][:, region].index_copy_(
                    1, pos, values[:, t : t + 1].to(self._kv_dtype)
                )

    def _kv_views_batched(self, slot):
        """Full region storage for a batched-decode attention call."""
        sub = self._slot_subidx[slot]
        if self._slot_is_sliding[slot]:
            return (
                self._keys_slide[sub],
                self._values_slide[sub],
                self._key_pos_slide[sub],
                None,
                None,
            )
        if self._kv_q8_full:
            return (
                self._keys_q8_full[sub],
                self._values_q8_full[sub],
                self._key_pos_batched,
                self._keys_q8_scale_full[sub],
                self._values_q8_scale_full[sub],
            )
        return (
            self._keys_full[sub],
            self._values_full[sub],
            self._key_pos_batched,
            None,
            None,
        )

    # -- batched short convolution (mirrors port._short_conv_batched) --
    def _short_conv_batched_static(self, slot, name, x, taps, dynamic=None):
        port = self._port
        if self._batch_count is not None:
            hist = self._conv_buf[
                slot,
                _CONV_KINDS[name],
                : self._batch_count * (self._layout.conv_taps - 1),
                : x.shape[-1],
            ]
            return short_conv_fused(
                x,
                hist,
                taps,
                dynamic,
                round_bf16=(port._rounding_mode == "bf16"),
                hist_seq_stride=self._layout.conv_taps - 1,
            )
        port = self._port
        hist = self._conv_buf[
            slot,
            _CONV_KINDS[name],
            self._conv_base : self._conv_base
            + (self._layout.conv_taps - 1),
            : x.shape[-1],
        ]
        return short_conv_fused(
            x,
            hist,
            taps,
            dynamic,
            round_bf16=(port._rounding_mode == "bf16"),
        )

    # -- batched attention (mirrors port._attention_core_batched) -------
    def _attention_batched_static(self, slot, layer, inputs, count, exec_q=None):
        port = self._port
        layout = self._layout
        eps = layout.norm_eps
        sliding = layout.sliding[layer]
        heads, kv_heads, dim = (
            layout.heads,
            layout.kv_heads,
            layout.head_dim,
        )
        q_in, k_in, v_in = inputs
        positions_row = self._pos_chunk_buf[:count]

        if sliding:
            tau = torch.ones(count, device=q_in.device)
        else:
            ratios = (positions_row.float() + 1) / layout.log_scale_floor
            tau = 1.0 + layout.log_scale_alpha * torch.log(
                torch.clamp(ratios, min=1.0)
            )

        # Fused projections (see StaticDecodeAdapter._attention_static).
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
                torch.stack([k_in, v_in]),
                self._kv_stacked_weights(layer),
            )  # [2, count, kv_width]
            projected_by_kind = {"k": kv_out[0], "v": kv_out[1]}

        if exec_q is not None:
            q = port._round(
                _l2_clip(
                    exec_q.float() * port._layer_weight(layer, "attn_q_clip"),
                    layout.qk_clip,
                )
            )
        else:
            q = port._round(
                _l2_clip(
                    segments["attn_q"].view(count, heads, dim)
                    * port._layer_weight(layer, "attn_q_clip"),
                    layout.qk_clip,
                )
            )
        q = port._round(q * tau.view(count, 1, 1))

        rel = port._round(
            _l2_clip(
                segments["attn_rel"].view(
                    count, heads, layout.relative_length
                )
                * port._layer_weight(layer, "attn_rel_clip"),
                layout.relative_clip,
            )
        )
        rel = port._round(rel * tau.view(count, 1, 1))

        sink = port._round(q_in @ port._layer_weight(layer, "attn_sink_proj").T)
        gate = segments["attn_gate"]

        convolved = []
        for x_in, kind in ((k_in, "k"), (v_in, "v")):
            projected = projected_by_kind[kind]
            dynamic = None
            if not sliding:
                dynamic = port._round(
                    x_in
                    @ port._layer_weight(layer, f"attn_{kind}_conv_proj").T
                ).view(count, kv_heads, layout.conv_taps)
            conv_out = self._short_conv_batched_static(
                slot,
                kind,
                projected,
                port._layer_weight(layer, f"attn_{kind}_conv"),
                dynamic,
            )
            convolved.append(conv_out.view(count, kv_heads, dim))
        k = port._round(_l2_clip(convolved[0], layout.qk_clip))
        v = port._round(_unweighted_norm(convolved[1], eps))

        if self._batch_count is not None:
            # Batched decode: token i is sequence i, each with its own KV
            # region, conv history region and position.
            self._kv_write_batched(
                slot, k.transpose(0, 1), v.transpose(0, 1), positions_row
            )
            (
                kv_keys,
                kv_values,
                kv_positions,
                kv_key_scales,
                kv_value_scales,
            ) = self._kv_views_batched(slot)
            context = decode_attention(
                q.to(self._kv_dtype),
                kv_keys,
                kv_values,
                rel.to(self._kv_dtype),
                self._rel_table(layer),
                sink.to(self._kv_dtype),
                positions_row,
                kv_positions,
                sliding=sliding,
                window=layout.window,
                rounding=port._rounding_mode,
                window_skip=False,
                key_scales=kv_key_scales,
                value_scales=kv_value_scales,
                kv_offsets=self._batch_offsets(sliding),
                kv_lens=(
                    self._kv_lens_slide if sliding else self._kv_lens_full
                )[:count],
            )
        else:
            self._kv_write(
                slot, k.transpose(0, 1), v.transpose(0, 1), positions_row
            )
            (
                kv_keys,
                kv_values,
                kv_positions,
                kv_key_scales,
                kv_value_scales,
            ) = self._kv_views(slot)

            attn_kernel = (
                prefill_attention if count >= 64 else decode_attention
            )
            # Ring readers must not use the in-kernel window skip (seq
            # indices are modulo window, not absolute positions).
            extra_kwargs = (
                {"window_skip": not sliding}
                if attn_kernel is decode_attention
                else {}
            )
            context = attn_kernel(
                q.to(self._kv_dtype),
                kv_keys,
                kv_values,
                rel.to(self._kv_dtype),
                self._rel_table(layer),
                sink.to(self._kv_dtype),
                positions_row,
                kv_positions,
                sliding=sliding,
                window=layout.window,
                rounding=port._rounding_mode,
                key_scales=kv_key_scales,
                value_scales=kv_value_scales,
                **extra_kwargs,
            )

        gated = port._round(
            context.reshape(count, heads * dim) * torch.sigmoid(gate)
        )
        attn_projected = self._proj_r(
            gated, port._layer_weight(layer, "attn_output")
        )
        return self._short_conv_batched_static(
            slot,
            "attn",
            attn_projected,
            port._layer_weight(layer, "attn_post_conv"),
        )

    # -- batched MoE (mirrors port._moe_batched grouped branch) ---------
    def _moe_batched_static(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        port = self._port
        layout = self._layout
        router = port._layer_weight(layer, "ffn_gate_inp")
        bias = port._weight(f"blk.{layer}.exp_probs_b.bias")
        scores = torch.sigmoid(x @ router.T)
        chosen = torch.topk(
            scores + bias, layout.experts_per_token, dim=-1
        ).indices
        chosen_scores = torch.gather(scores, 1, chosen)
        weights = chosen_scores / (
            chosen_scores.sum(dim=-1, keepdim=True) + ROUTING_EPSILON
        ) * layout.route_scale

        if port._loader.tensor_type_id(
            f"blk.{layer}.ffn_gate_up_exps.weight"
        ) != 8:
            # Mixed-quant checkpoint: Q4_K gate_up from the resident blocks,
            # down native (Q8_0 kernel or Q5_0 kernel per layer).
            gu = self._q4k_gu_layers.get(layer)
            dn = self._q8_dn_layers.get(layer)
            if gu is None or dn is None:
                raise RuntimeError(
                    "mixed-quant prefill needs resident expert blocks: "
                    "build the adapter with q4k_experts=True"
                )
            gate_up = port._round(
                q4k_grouped_expert_gemm_capturable(x, chosen, *gu)
            )
            num_tokens, num_slots = chosen.shape
            flat_activation = moe_activation(
                gate_up,
                layout.gate_softcap,
                layout.up_softcap,
                round_bf16=(port._rounding_mode == "bf16"),
            )
            down_sum = q8_grouped_expert_gemm_capturable_weighted_sum(
                flat_activation,
                chosen.reshape(-1, 1),
                dn[0],
                dn[1],
                weights.reshape(-1),
                out_slots=num_slots,
                round_bf16=(port._rounding_mode == "bf16"),
            )
            return port._round(down_sum)

        gu_s, gu_q, dn_s, dn_q = port._q8_expert_blocks(layer)
        gate_up = port._round(
            q8_grouped_expert_gemm_capturable(x, chosen, gu_s, gu_q)
        )
        num_tokens, num_slots = chosen.shape
        flat_activation = moe_activation(
            gate_up,
            layout.gate_softcap,
            layout.up_softcap,
            round_bf16=(port._rounding_mode == "bf16"),
        )
        # Fused epilogue: per-slot BF16 round + routing-weight multiply
        # in the down GEMM, deterministic slot reduction after (see
        # q8_grouped_expert_gemm_capturable_weighted_sum).  The final
        # _round matches the previous two-step path's second round.
        down_sum = q8_grouped_expert_gemm_capturable_weighted_sum(
            flat_activation,
            chosen.reshape(-1, 1),
            dn_s,
            dn_q,
            weights.reshape(-1),
            out_slots=num_slots,
            round_bf16=(port._rounding_mode == "bf16"),
        )
        return port._round(down_sum)

    # -- executor callables (dispatch on chunk size) --------------------
    def attention_fn(self, visit, inputs):
        if inputs.input_qkv is None:
            raise ValueError("adapter requires AttentionInputs.input_qkv")
        count = inputs.input_qkv.shape[0]
        if count == 1:
            return super().attention_fn(visit, inputs)
        if visit.visit_index >= self._num_slots:
            raise ValueError(f"visit_index {visit.visit_index} out of range")
        stream_inputs = tuple(
            inputs.input_qkv[:, s].float() for s in range(3)
        )
        out = self._attention_batched_static(
            visit.visit_index,
            visit.layer_idx,
            stream_inputs,
            count,
            exec_q=inputs.q,
        )
        return out.to(inputs.current_mix.dtype)

    def moe_fn(self, visit, inputs):
        port = self._port
        count = inputs.moe_input.shape[0]
        if count == 1:
            return super().moe_fn(visit, inputs)
        moe_out = self._moe_batched_static(
            visit.layer_idx, inputs.moe_input.float()
        )
        ffn_out = self._short_conv_batched_static(
            visit.visit_index,
            "ffn",
            moe_out,
            port._layer_weight(visit.layer_idx, "ffn_post_conv"),
        )
        self.last_ffn_out = ffn_out
        if port._rounding_mode == "bf16":
            residual = inputs.current_sources[:, -1].float()
            delta = port._round(residual + ffn_out) - residual
        else:
            delta = ffn_out
        return delta.to(inputs.moe_input.dtype)


class GraphedBatchedPrefill:
    """Graphed chunked prefill over the static batched adapter."""

    def __init__(
        self,
        executor,
        adapter: StaticBatchedAdapter,
        port: InklingModelReference,
        chunk_size: int = 512,
    ):
        if chunk_size <= 0 or chunk_size > adapter._max_chunk:
            raise ValueError(
                f"chunk_size must be in (0, {adapter._max_chunk}]"
            )
        self._executor = executor
        self._adapter = adapter
        self._port = port
        self._chunk_size = chunk_size
        self._graphs: dict[int, tuple[object, torch.Tensor]] = {}
        # Keep every layer's Q8 blocks resident during capture (no
        # eviction frees/allocs inside the captured region).
        port._q8_layer_capacity = max(
            port._q8_layer_capacity, port.layout.layers
        )

    def _build_graph(self, count: int) -> None:
        # Custom streaming capture: retain_records=False + on_visit
        # keeping only the last record, so the graph pool holds peak
        # live intermediates (~one visit) instead of all 48 visits.
        adapter = self._adapter
        adapter.seq_len = adapter._max_len
        v0_static = torch.zeros(
            (count, self._port.layout.hidden),
            device=self._port._device,
            dtype=torch.bfloat16,
        )
        for _ in range(2):
            self._executor.run_full_schedule(
                v0_static, use_static_bank=True, retain_records=False
            )
        torch.cuda.synchronize()
        last_record: list = []

        def _keep_last(record):
            last_record[:] = [record]

        prev_callback = self._executor._on_visit
        self._executor._on_visit = _keep_last
        try:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                bank = self._executor.run_full_schedule(
                    v0_static, use_static_bank=True, retain_records=False
                )[1]
        finally:
            self._executor._on_visit = prev_callback
        self._graphs[count] = (graph, adapter.last_ffn_out, last_record, bank, v0_static)

    def ensure_graphs(self, sizes) -> None:
        """Build graphs for chunk sizes (call before any forward runs;
        capture warmups pollute adapter state)."""
        for size in sizes:
            if size not in self._graphs:
                self._build_graph(int(size))

    def _forward_chunk(
        self, toks, start: int, last_only: bool = False, compute_head: bool = True
    ) -> torch.Tensor | None:
        """Forward one chunk at absolute position ``start``.

        Returns logits [len(toks), vocab] (or [1, vocab] when
        ``last_only``; ``None`` when ``compute_head`` is False);
        adapter state advances to ``start + len(toks)``.  Graph for
        len(toks) must pre-exist.
        """
        port = self._port
        adapter = self._adapter
        count = len(toks)
        if count not in self._graphs:
            raise ValueError(
                f"no graph for chunk size {count}; call ensure_graphs first"
            )
        v0 = port.embedding_rows_normed(toks).to(torch.bfloat16)
        adapter.set_chunk_position(start, count)
        graph, ffn_ref, last_record, bank, v0_static = self._graphs[count]
        adapter.last_ffn_out = ffn_ref
        v0_static.copy_(v0)
        graph.replay()
        if not compute_head:
            return None
        final_hidden = (
            last_record[0].moe.current_sources[:, -1].float() + ffn_ref
        )
        stack = [bank.v0, *[b for b in bank.completed_blocks[:3]]]
        final_mix = port._block_mix_batched(
            stack,
            final_hidden,
            port._weight("output_res_query.weight").reshape(1, -1),
            port.layout.norm_eps,
        )[:, 0]
        if last_only:
            final_mix = final_mix[-1:]
        return port._logits_from_final_batched(final_mix)

    def has_graph(self, count: int) -> bool:
        return int(count) in self._graphs

    def prefill_suffix_graphed(self, token_ids, start: int):
        """Graphed-forward ``token_ids[start:]`` over resident state.

        Assumes KV/conv/position already reflect the first ``start``
        tokens (prefix-cache resume).  Processes full chunk_size
        chunks (and a final partial chunk) only while their graphs
        already exist -- building a graph here would pollute the
        resident state with capture warmups.  Returns
        ``(last_logits_row_or_None, reached)`` where ``reached`` is
        the absolute position advanced to; the caller finishes any
        remaining tail (e.g. via single-token decode).  When the
        suffix is empty, returns ``(None, start)``.
        """
        token_ids = [int(t) for t in token_ids]
        pos = start
        last_row = None
        while pos < len(token_ids):
            remaining = len(token_ids) - pos
            count = min(self._chunk_size, remaining)
            if not self.has_graph(count):
                break
            is_final = pos + count == len(token_ids)
            if is_final:
                last_row = self._forward_chunk(
                    token_ids[pos:pos + count], pos, last_only=True
                )[-1]
            else:
                self._forward_chunk(
                    token_ids[pos:pos + count], pos, compute_head=False
                )
            pos += count
        return last_row, pos

    def prefill(self, token_ids, last_only: bool = False) -> torch.Tensor:
        """Prefill a fresh sequence; returns logits [len, vocab].

        With ``last_only``, returns only the final position's logits
        [1, vocab] and skips the LM head for earlier chunks.  Serving
        consumes only that row; computing/storing all-position
        logits costs gigabytes and, with experts resident, pushed
        the allocator past physical VRAM into WDDM paging (measured
        30 s for the final cat on a 4773-token prompt).
        """
        adapter = self._adapter
        token_ids = [int(t) for t in token_ids]
        if not token_ids:
            raise ValueError("prefill requires at least one token")
        # Fresh sequence: position resets below (reset_sequence), so
        # only this request's own length must fit.  Checking the
        # stale position instead rejects valid repeated prefills
        # once cumulative prefill length passes max_len.
        if len(token_ids) > adapter._max_len:
            raise ValueError("sequence exceeds adapter max_len")

        chunks = [
            (start, token_ids[start : start + self._chunk_size])
            for start in range(0, len(token_ids), self._chunk_size)
        ]
        # Build any missing chunk graphs BEFORE running chunks (their
        # warmups pollute adapter state; reset afterwards).
        self.ensure_graphs({len(toks) for _, toks in chunks})
        adapter.reset_sequence()

        if last_only:
            for start, toks in chunks[:-1]:
                self._forward_chunk(toks, start, compute_head=False)
            start, toks = chunks[-1]
            return self._forward_chunk(toks, start, last_only=True)
        outputs = [
            self._forward_chunk(toks, start) for start, toks in chunks
        ]
        return torch.cat(outputs, dim=0)


__all__ = ["StaticBatchedAdapter", "GraphedBatchedPrefill"]

