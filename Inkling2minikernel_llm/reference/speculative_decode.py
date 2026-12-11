"""N-gram speculative decoding over the graphed batched prefill.

Draft tokens come from a simple n-gram model over the token history;
verification is one batched forward (the pending token plus drafted
tokens) whose per-position logits accept/reject the draft prefix
exactly (greedy verification against the same forward path, so the
output sequence is identical to sequential greedy decoding through
``GraphedBatchedPrefill._forward_chunk``).  On rejection the static
KV/conv buffers are restored from a pre-round snapshot and the
accepted prefix is re-forwarded to rebuild conv state.
"""

from __future__ import annotations

import torch

from reference.static_batched_adapter import GraphedBatchedPrefill


def _ngram_next(history: list[int], n: int = 3) -> int | None:
    if len(history) < n:
        return None
    key = tuple(history[-n:])
    best_token = None
    best_rank = None
    for i in range(len(history) - n):
        if tuple(history[i : i + n]) == key:
            tok = history[i + n]
            # Rank by (frequency, recency): recompute cheaply by
            # scanning occurrences from the end.
            freq = 0
            last = -1
            for j in range(len(history) - n):
                if tuple(history[j : j + n]) == key and history[j + n] == tok:
                    freq += 1
                    last = j
            rank = (freq, last)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_token = tok
    return best_token


def _propose(history: list[int], max_draft: int, n: int = 3) -> list[int]:
    draft = []
    seq = list(history)
    for _ in range(max_draft):
        tok = _ngram_next(seq, n)
        if tok is None:
            break
        draft.append(tok)
        seq.append(tok)
    return draft


class NGramSpeculativeDecoder:
    """Greedy speculative decoding on a GraphedBatchedPrefill driver."""

    def __init__(
        self,
        graphed: GraphedBatchedPrefill,
        adapter,
        max_draft: int = 4,
        ngram: int = 3,
    ):
        if max_draft < 1:
            raise ValueError("max_draft must be >= 1")
        self._graphed = graphed
        self._adapter = adapter
        self._max_draft = max_draft
        self._ngram = ngram
        # Chunk sizes used: 1 (pending only / accepted-prefix rebuild)
        # up to 1 + max_draft-1 (pending + drafts).  Build upfront:
        # capture warmups pollute adapter state, which prefill resets.
        graphed.ensure_graphs(range(1, max_draft + 1))
        self.stats = {
            "rounds": 0,
            "draft_proposed": 0,
            "draft_accepted": 0,
        }

    def _snapshot(self):
        adapter = self._adapter
        pos = adapter.position
        return (
            adapter._keys_buf[:, :, :pos, :].clone(),
            adapter._values_buf[:, :, :pos, :].clone(),
            adapter._conv_buf.clone(),
            pos,
        )

    def _restore(self, snap) -> None:
        keys, values, conv, pos = snap
        adapter = self._adapter
        adapter._keys_buf[:, :, :pos, :].copy_(keys)
        adapter._values_buf[:, :, :pos, :].copy_(values)
        adapter._conv_buf.copy_(conv)
        adapter.set_position(pos)

    def generate(self, prompt_tokens, num_new: int) -> list[int]:
        """Greedy-decode ``num_new`` tokens after the prompt.

        Returns the generated token ids (prompt excluded).  Adapter
        state must be fresh (prefill resets it).
        """
        if num_new < 0:
            raise ValueError("num_new must be >= 0")
        adapter = self._adapter
        logits = self._graphed.prefill(prompt_tokens)
        history = [int(t) for t in prompt_tokens]
        last_logits = logits[-1]
        pending = int(last_logits.argmax())
        generated: list[int] = []
        self.stats = {"rounds": 0, "draft_proposed": 0, "draft_accepted": 0}

        while len(generated) < num_new:
            draft = _propose(
                history + [pending], self._max_draft - 1, self._ngram
            )
            chunk = [pending] + draft
            start = adapter.position
            snap = self._snapshot()
            vlogits = self._graphed._forward_chunk(chunk, start)
            self.stats["rounds"] += 1
            self.stats["draft_proposed"] += len(draft)

            # vlogits[0] is the logits row after consuming pending;
            # draft[i] is accepted iff it matches argmax of the row
            # produced by the previously consumed token.
            cur = vlogits[0]
            accepted = 0
            for i, tok in enumerate(draft):
                if int(cur.argmax()) != tok:
                    break
                accepted += 1
                cur = vlogits[i + 1]
            self.stats["draft_accepted"] += accepted

            if accepted < len(draft):
                self._restore(snap)
                consumed = chunk[: 1 + accepted]
                self._graphed._forward_chunk(consumed, start)
            else:
                consumed = chunk

            history += consumed
            generated += consumed
            last_logits = cur
            pending = int(cur.argmax())

        return generated[:num_new]


__all__ = ["NGramSpeculativeDecoder"]
