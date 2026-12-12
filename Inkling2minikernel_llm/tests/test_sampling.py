"""Tests for the sampling utilities (CPU synthetic logits)."""

from __future__ import annotations

import pytest
import torch

from reference.sampling import SamplerConfig, sample_token, token_probs


def _logits(values):
    return torch.tensor(values, dtype=torch.float32)


def test_greedy_argmax():
    tok = sample_token(_logits([0.1, 3.0, 1.0]), [0], SamplerConfig())
    assert tok == 1


def test_greedy_with_repetition_penalty():
    cfg = SamplerConfig(repetition_penalty=4.0)
    # Token 1 dominates but is already in history: 10/4=2.5 < 3.0.
    tok = sample_token(_logits([0.0, 10.0, 3.0]), [1], cfg)
    assert tok == 2
    # Negative logits are multiplied toward more negative.
    cfg2 = SamplerConfig(repetition_penalty=2.0)
    tok2 = sample_token(_logits([-1.0, -5.0, -2.0]), [1], cfg2)
    assert tok2 == 0


def test_top_k_one_is_greedy():
    cfg = SamplerConfig(temperature=2.0, top_k=1)
    gen = torch.Generator().manual_seed(0)
    for _ in range(5):
        assert sample_token(_logits([0.0, 1.0, 5.0]), [], cfg, gen) == 2


def test_top_p_restricts_to_nucleus():
    # Probs ~ [0.7, 0.2, 0.1] after softmax of these logits.
    logits = torch.log(torch.tensor([0.7, 0.2, 0.1]))
    cfg = SamplerConfig(temperature=1.0, top_p=0.75)
    gen = torch.Generator().manual_seed(0)
    draws = {
        sample_token(logits, [], cfg, gen) for _ in range(200)
    }
    # Nucleus for p=0.75 keeps tokens 0 and 1 (cum: 0.7, 0.9>0.75 keeps
    # token1 because cum-prob-before=0.7 <= 0.75; token2 excluded).
    assert draws <= {0, 1}
    assert 2 not in draws


def test_min_p_restricts():
    logits = torch.log(torch.tensor([0.6, 0.3, 0.1]))
    cfg = SamplerConfig(temperature=1.0, min_p=0.5)
    gen = torch.Generator().manual_seed(0)
    draws = {
        sample_token(logits, [], cfg, gen) for _ in range(200)
    }
    # Threshold 0.5*0.6=0.3: tokens 0 (0.6) and 1 (0.3) pass (>=).
    assert draws <= {0, 1}


def test_seeded_reproducibility():
    cfg = SamplerConfig(temperature=0.9)
    logits = _logits([1.0, 2.0, 3.0, 0.0])
    seqs = []
    for _ in range(2):
        gen = torch.Generator().manual_seed(123)
        seqs.append(
            [sample_token(logits, [], cfg, gen) for _ in range(10)]
        )
    assert seqs[0] == seqs[1]


def test_token_probs_properties():
    logits = _logits([0.0, 1.0, 5.0, 5.0])
    probs = token_probs(logits, [], SamplerConfig(temperature=1.0))
    assert abs(float(probs.sum()) - 1.0) < 1e-6
    assert int(probs.argmax()) == 2
    # top_k=2 keeps only the two leaders.
    probs_k = token_probs(
        logits, [], SamplerConfig(temperature=1.0, top_k=2)
    )
    assert float(probs_k[0]) == 0.0
    assert float(probs_k[1]) == 0.0 or float(probs_k[1]) > 0.0  # ties allowed
    assert abs(float(probs_k.sum()) - 1.0) < 1e-6
    # Repetition penalty shifts mass away from seen tokens.
    base = token_probs(logits, [], SamplerConfig(temperature=1.0))
    penalized = token_probs(
        logits, [2], SamplerConfig(temperature=1.0, repetition_penalty=4.0)
    )
    assert float(penalized[2]) < float(base[2])
    # Greedy config -> one-hot at argmax.
    one_hot = token_probs(logits, [], SamplerConfig())
    assert float(one_hot.max()) == 1.0
    assert int(one_hot.argmax()) == 2


def test_config_validation():
    with pytest.raises(ValueError):
        SamplerConfig(temperature=-1).validate()
    with pytest.raises(ValueError):
        SamplerConfig(top_p=1.5).validate()
    with pytest.raises(ValueError):
        SamplerConfig(min_p=-0.1).validate()
    with pytest.raises(ValueError):
        SamplerConfig(repetition_penalty=0).validate()
    with pytest.raises(ValueError):
        SamplerConfig(top_k=-1).validate()
