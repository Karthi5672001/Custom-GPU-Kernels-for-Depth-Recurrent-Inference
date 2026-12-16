"""Token sampling utilities (greedy / temperature / top-k / top-p /
min-p / repetition penalty).  Pure torch ops on a logits vector;
used by the text demo.  Speculative decoding remains greedy-only
(verification compares against argmax of the raw logits).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class SamplerConfig:
    temperature: float = 0.0  # 0 = greedy
    top_k: int = 0  # 0 = disabled
    top_p: float = 1.0  # 1.0 = disabled
    min_p: float = 0.0  # 0.0 = disabled (relative to max prob)
    repetition_penalty: float = 1.0  # >1 penalizes already-seen tokens

    def validate(self) -> None:
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1]")
        if not (0.0 <= self.min_p <= 1.0):
            raise ValueError("min_p must be in [0, 1]")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")

    @property
    def is_greedy(self) -> bool:
        return (
            self.temperature == 0.0
            and self.top_k == 0
            and self.top_p == 1.0
            and self.min_p == 0.0
            and self.repetition_penalty == 1.0
        )


def _penalized_scores(logits, history_ids, config: SamplerConfig):
    scores = logits.float().clone()
    if config.repetition_penalty != 1.0 and len(history_ids) > 0:
        seen = torch.unique(
            torch.tensor(
                [int(t) for t in history_ids], device=scores.device
            )
        )
        seen_scores = scores[seen]
        scores[seen] = torch.where(
            seen_scores > 0,
            seen_scores / config.repetition_penalty,
            seen_scores * config.repetition_penalty,
        )
    return scores


def token_probs(logits, history_ids, config: SamplerConfig) -> torch.Tensor:
    """Sampling distribution for one position (temperature > 0 path).

    Applies repetition penalty, temperature, top-k, top-p, min-p in
    that order and renormalizes.  For temperature == 0 returns a
    one-hot distribution at the penalized argmax.
    """
    config.validate()
    scores = _penalized_scores(logits, history_ids, config)
    if config.temperature == 0.0:
        probs = torch.zeros_like(scores)
        probs[int(scores.argmax())] = 1.0
        return probs
    probs = torch.softmax(scores / config.temperature, dim=-1)
    vocab = probs.shape[-1]
    if config.top_k > 0:
        k = min(config.top_k, vocab)
        top_values, _ = torch.topk(probs, k)
        probs = torch.where(
            probs >= top_values[-1], probs, torch.zeros_like(probs)
        )
    if config.top_p < 1.0:
        sorted_probs, indices = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        cutoff = cumulative - sorted_probs > config.top_p
        sorted_probs = torch.where(
            cutoff, torch.zeros_like(sorted_probs), sorted_probs
        )
        filtered = torch.zeros_like(probs)
        filtered[indices] = sorted_probs
        probs = filtered
    if config.min_p > 0.0:
        threshold = config.min_p * probs.max()
        probs = torch.where(
            probs >= threshold, probs, torch.zeros_like(probs)
        )
    total = float(probs.sum())
    if total <= 0.0:
        probs = torch.zeros_like(scores)
        probs[int(scores.argmax())] = 1.0
        return probs
    return probs / total


def sample_token(
    logits: torch.Tensor,
    history_ids,
    config: SamplerConfig,
    generator: torch.Generator | None = None,
) -> int:
    """Sample one token id from ``logits`` under ``config``.

    ``history_ids`` (prompt + already generated) feeds the repetition
    penalty.  Greedy (temperature 0) applies the penalty then argmax.
    """
    config.validate()
    if config.temperature == 0.0 and config.top_k == 0 \
            and config.top_p == 1.0 and config.min_p == 0.0:
        if config.repetition_penalty != 1.0:
            scores = _penalized_scores(logits, history_ids, config)
        else:
            # Argmax is dtype-order invariant; skip the FP32 clone
            # _penalized_scores would make of the logits vector.
            scores = logits
        return int(scores.argmax())
    probs = token_probs(logits, history_ids, config)
    return int(torch.multinomial(probs, 1, generator=generator))


__all__ = ["SamplerConfig", "sample_token", "token_probs"]
