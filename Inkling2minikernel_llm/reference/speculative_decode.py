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

from array import array

import torch

from reference.sampling import token_probs
from reference.static_batched_adapter import GraphedBatchedPrefill


def _ngram_next_slow(history: list[int], n: int = 3) -> int | None:
    """Frequency-ranked next token (fallback if array('I') is not 4B)."""
    if len(history) < n:
        return None
    key = tuple(history[-n:])
    best_token = None
    best_rank = None
    for i in range(len(history) - n):
        if tuple(history[i : i + n]) == key:
            tok = history[i + n]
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


def _freq_successor(data: bytes, key: bytes, nn: int) -> int | None:
    """Frequency-ranked successor of ``key`` occurrences in ``data``.

    ``data``/``key`` are 4-byte little-endian token-id encodings;
    only 4-aligned occurrence starts count, and an occurrence must
    leave a following token.  Ranking (count, last occurrence)
    matches the original O(n^2) implementation exactly; occurrence
    discovery via bytes.rfind (C memmem) keeps it fast.
    """
    counts: dict[int, int] = {}
    last: dict[int, int] = {}
    end = len(data) - 4
    pos = data.rfind(key, 0, end)
    klen = len(key)
    while pos != -1:
        if pos % 4 == 0:
            idx = pos // 4
            tok = int.from_bytes(
                data[(idx + nn) * 4 : (idx + nn) * 4 + 4], "little"
            )
            counts[tok] = counts.get(tok, 0) + 1
            # Traversal is descending: first sighting is the most
            # recent occurrence - keep it (matches slow path ranking).
            if tok not in last:
                last[tok] = idx
        end = pos + klen - 4
        if end <= 0:
            break
        pos = data.rfind(key, 0, end)
    if not counts:
        return None
    return max(counts, key=lambda t: (counts[t], last[t]))


def _ngram_next(history: list[int], n: int = 3) -> int | None:
    if array("I").itemsize != 4:
        return _ngram_next_slow(history, n)
    if len(history) <= n:
        return None
    data = array("I", history).tobytes()
    return _freq_successor(data, array("I", history[-n:]).tobytes(), n)


def _propose(history: list[int], max_draft: int, n: int = 3) -> list[int]:
    # Longest-context match first (6-gram down to 2-gram), chained.
    # Draft choice never affects correctness (verification decides).
    # Occurrences are searched in the original history bytes; the
    # chained suffix (including drafted tokens) is the lookup key.
    if max_draft <= 0 or len(history) < 2:
        return []
    if array("I").itemsize != 4:
        draft = []
        seq = list(history)
        for _ in range(max_draft):
            tok = None
            for nn in range(6, 1, -1):
                if len(seq) >= nn:
                    tok = _ngram_next_slow(seq, nn)
                    if tok is not None:
                        break
            if tok is None:
                break
            draft.append(tok)
            seq.append(tok)
        return draft
    data = array("I", history).tobytes()
    draft = []
    seq = list(history)
    for _ in range(max_draft):
        tok = None
        for nn in range(6, 1, -1):
            if len(seq) >= nn:
                tok = _freq_successor(
                    data, array("I", seq[-nn:]).tobytes(), nn
                )
                if tok is not None:
                    break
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
        # Full-slot KV is intentionally not snapshotted: entries at
        # positions >= pos written by a rejected draft are masked by
        # causal distances (key_pos > q_pos) until overwritten by the
        # re-forwarded accepted prefix, for both bf16 and Q8 storage.
        # Ring slots are snapshotted because draft writes wrap and
        # destroy still-valid entries; conv state is recurrent.
        adapter = self._adapter
        return (
            adapter._keys_slide.clone(),
            adapter._values_slide.clone(),
            adapter._key_pos_slide.clone(),
            adapter._conv_buf.clone(),
            adapter.position,
        )

    def _restore(self, snap) -> None:
        keys_s, values_s, key_pos_s, conv, pos = snap
        adapter = self._adapter
        adapter._keys_slide.copy_(keys_s)
        adapter._values_slide.copy_(values_s)
        adapter._key_pos_slide.copy_(key_pos_s)
        adapter._conv_buf.copy_(conv)
        adapter.set_position(pos)

    def _generate_sampled(self, prompt_tokens, num_new, config, seed) -> list[int]:
        graphed = self._graphed
        adapter = self._adapter
        logits = graphed.prefill(prompt_tokens, last_only=True)
        history = [int(t) for t in prompt_tokens]
        device = logits.device
        gen = torch.Generator(device=device).manual_seed(seed)
        probs0 = token_probs(logits[-1], history, config)
        pending = int(torch.multinomial(probs0, 1, generator=gen))
        generated: list[int] = []
        self.stats = {"rounds": 0, "draft_proposed": 0, "draft_accepted": 0}

        while len(generated) < num_new:
            draft = _propose(
                history + [pending], self._max_draft - 1, self._ngram
            )
            chunk = [pending] + draft
            start = adapter.position
            snap = self._snapshot() if draft else None
            vlogits = graphed._forward_chunk(chunk, start)
            self.stats["rounds"] += 1
            self.stats["draft_proposed"] += len(draft)

            probs = token_probs(vlogits[0], history + [pending], config)
            accepted = 0
            rejected_at = None
            for i, tok in enumerate(draft):
                u = float(torch.rand((), device=device, generator=gen))
                if u < min(1.0, float(probs[tok])):
                    accepted += 1
                    probs = token_probs(
                        vlogits[i + 1],
                        history + chunk[: i + 2],
                        config,
                    )
                else:
                    rejected_at = i
                    break
            self.stats["draft_accepted"] += accepted

            if rejected_at is not None:
                adjusted = probs.clone()
                adjusted[draft[rejected_at]] = 0.0
                total = float(adjusted.sum())
                if total > 0:
                    new_pending = int(
                        torch.multinomial(
                            adjusted / total, 1, generator=gen
                        )
                    )
                else:
                    new_pending = int(probs.argmax())
                self._restore(snap)
                graphed._forward_chunk(chunk[: 1 + accepted], start)
            else:
                new_pending = int(
                    torch.multinomial(probs, 1, generator=gen)
                )

            consumed = chunk[: 1 + accepted]
            history += consumed
            generated += consumed
            pending = new_pending

        return generated[:num_new]

    def generate(self, prompt_tokens, num_new: int, config=None, seed: int = 0) -> list[int]:
        """Generate ``num_new`` tokens after the prompt.

        Greedy when ``config`` is None or greedy; otherwise proper
        speculative sampling (draft accepted w.p. min(1, p/q) with a
        point-mass draft distribution, resampled on rejection), which
        preserves the target sampler's distribution exactly.
        Returns the generated token ids (prompt excluded).  Adapter
        state must be fresh (prefill resets it).
        """
        if num_new < 0:
            raise ValueError("num_new must be >= 0")
        if config is not None and not config.is_greedy:
            return self._generate_sampled(prompt_tokens, num_new, config, seed)
        adapter = self._adapter
        logits = self._graphed.prefill(prompt_tokens, last_only=True)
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
            snap = self._snapshot() if draft else None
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
