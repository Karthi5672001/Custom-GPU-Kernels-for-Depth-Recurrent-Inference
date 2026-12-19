"""Continuous-batching scheduler over the static batched adapter.

Each step decodes one token for every active sequence in a single
batched call (per-token KV regions, conv history and positions -- see
``StaticBatchedAdapter.set_batched_decode``).  New requests are admitted
into a free sequence region by a chunked eager prefill (no graph: a
captured prefill graph bakes its sequence region at capture time, the
capture-residency coupling noted in docs/WU11_RESEARCH.md); finished
ones retire and free their region.

Greedy only for now.  Eager by design for this unit: the batched decode
path is region-agnostic (runtime KV offsets), so a single CUDA graph per
batch size can be captured on top later.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class _Request:
    prompt: list[int]
    max_tokens: int
    generated: list[int] = field(default_factory=list)
    logits: torch.Tensor | None = None
    next_token: int = 0
    finished: bool = False


class BatchedScheduler:
    """Admission, slot allocation and batched steps for B sequences."""

    def __init__(self, executor, adapter, port, max_chunk: int = 512):
        self._executor = executor
        self._adapter = adapter
        self._port = port
        self._max_chunk = int(max_chunk)
        if self._max_chunk < 1:
            raise ValueError("max_chunk must be positive")
        self._slots: list[_Request | None] = [None] * adapter._num_sequences
        self._positions = [0] * adapter._num_sequences
        self._pending: list[_Request] = []
        self._finished: list[_Request] = []
        self._eos = None
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._v0_static = None
        self._logits_static = None

    def capture_graphs(self) -> None:
        """Capture one batched-decode graph per batch size (call when idle).

        The batched path takes runtime KV offsets and positions, so a graph
        is valid for any request mix: only the batch *size* is baked in.
        Capture writes into the KV/conv regions, so all sequences must be
        empty (fresh scheduler or after ``run``).
        """
        if self._graphs or self._pending or any(
            r is not None for r in self._slots
        ):
            return
        adapter = self._adapter
        device = self._port._device
        max_b = adapter._num_sequences
        self._v0_static = torch.zeros(
            max_b, self._port.layout.hidden, device=device, dtype=torch.bfloat16
        )
        self._logits_static = torch.empty(
            max_b,
            self._port.layout.vocabulary,
            device=device,
            dtype=torch.float32,
        )
        for count in range(1, max_b + 1):
            adapter.set_batched_decode(count)
            adapter.set_batch_positions(
                torch.zeros(count, dtype=torch.int64, device=device)
            )
            v0 = self._v0_static[:count]
            for _ in range(2):
                records, bank = self._executor.run_full_schedule(
                    v0, use_static_bank=True, retain_records=True
                )
                self._head(records, bank)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                records, bank = self._executor.run_full_schedule(
                    v0, use_static_bank=True, retain_records=True
                )
                self._logits_static[:count].copy_(
                    self._head(records, bank)
                )
            adapter.set_batched_decode(None)
            self._graphs[count] = graph

    # -- ingress -------------------------------------------------------
    def submit(self, prompt_ids, max_tokens: int) -> _Request:
        if not prompt_ids:
            raise ValueError("prompt must have at least one token")
        if max_tokens < 0:
            raise ValueError("max_tokens must be >= 0")
        request = _Request([int(t) for t in prompt_ids], int(max_tokens))
        self._pending.append(request)
        return request

    def set_eos_token(self, token_id: int | None) -> None:
        self._eos = None if token_id is None else int(token_id)

    # -- internals -----------------------------------------------------
    def _head(self, records, bank) -> torch.Tensor:
        """Logits [count, vocab] from the last visit (mirrors _forward_chunk)."""
        port = self._port
        final_hidden = (
            records[-1].moe.current_sources[:, -1].float()
            + self._adapter.last_ffn_out
        )
        stack = [bank.v0, *[b for b in bank.completed_blocks[:3]]]
        final_mix = port._block_mix_batched(
            stack,
            final_hidden,
            port._weight("output_res_query.weight").reshape(1, -1),
            port.layout.norm_eps,
        )[:, 0]
        return port._logits_from_final_batched(final_mix)

    def _admit(self) -> None:
        adapter = self._adapter
        for slot, occupant in enumerate(self._slots):
            if occupant is not None or not self._pending:
                continue
            request = self._pending.pop(0)
            adapter.select_sequence(slot)
            adapter.reset_region(slot)
            logits = None
            for start in range(0, len(request.prompt), self._max_chunk):
                chunk = request.prompt[start : start + self._max_chunk]
                adapter.set_chunk_position(start, len(chunk))
                v0 = self._port.embedding_rows_normed(chunk).to(
                    torch.bfloat16
                )
                records, bank = self._executor.run_full_schedule(
                    v0, use_static_bank=True, retain_records=True
                )
                logits = self._head(records, bank)[-1]
            request.logits = logits
            request.next_token = int(logits.argmax())
            self._positions[slot] = len(request.prompt)
            adapter.set_sequence_positions(self._positions)
            if request.max_tokens == 0:
                request.finished = True
                self._finished.append(request)
            else:
                self._slots[slot] = request

    # -- one batched step ---------------------------------------------
    def step(self) -> int:
        """Admit pending requests, decode one token per active sequence.

        Returns the number of sequences that were active.
        """
        self._admit()
        active = [
            (slot, request)
            for slot, request in enumerate(self._slots)
            if request is not None
        ]
        if not active:
            return 0
        adapter = self._adapter
        count = len(active)
        tokens = [request.next_token for _, request in active]
        positions = [self._positions[slot] for slot, _ in active]

        adapter.set_batch_positions(
            torch.tensor(positions, device=self._port._device)
        )
        v0 = torch.stack(
            [self._port.embedding_row_normed(t) for t in tokens]
        ).to(torch.bfloat16)
        graph = self._graphs.get(count)
        if graph is not None:
            self._v0_static[:count].copy_(v0)
            graph.replay()
            logits = self._logits_static[:count]
        else:
            adapter.set_batched_decode(count)
            records, bank = self._executor.run_full_schedule(
                v0, use_static_bank=True, retain_records=True
            )
            logits = self._head(records, bank)
            adapter.set_batched_decode(None)

        for row, (slot, request) in enumerate(active):
            token = int(logits[row].argmax())
            request.logits = logits[row]
            request.generated.append(token)
            request.next_token = token
            self._positions[slot] += 1
            done = (
                len(request.generated) >= request.max_tokens
                or (self._eos is not None and token == self._eos)
            )
            if done:
                request.finished = True
                self._finished.append(request)
                self._slots[slot] = None
        adapter.set_sequence_positions(self._positions)
        return count

    def run(self, max_steps: int | None = None) -> list[_Request]:
        """Drain pending requests; returns the finished ones in order."""
        steps = 0
        while self._pending or any(r is not None for r in self._slots):
            self.step()
            steps += 1
            if max_steps is not None and steps >= max_steps:
                raise RuntimeError(f"scheduler did not drain in {max_steps}")
        return self._finished

    def has_work(self) -> bool:
        """True while requests are pending or active."""
        return bool(self._pending) or any(
            request is not None for request in self._slots
        )

    def cancel(self, request: _Request) -> None:
        """Retire a request early (e.g. the client hit a stop string)."""
        request.finished = True
        for slot, occupant in enumerate(self._slots):
            if occupant is request:
                self._slots[slot] = None


__all__ = ["BatchedScheduler"]
