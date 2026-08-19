"""Composite confidence scoring for the end-to-end pipeline (thesis §4.5.1).

A single 0-1 score combining the ASR model's mean token probability and the MT model's
length-normalised sequence probability. Pure stdlib (math only) so it is unit-testable offline.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def seq_logprob_to_prob(avg_token_logprob: float) -> float:
    """Map an average per-token log-probability (<= 0) to a (0,1] confidence via exp()."""
    return _clip01(math.exp(avg_token_logprob))


@dataclass
class ConfidenceWeights:
    asr_weight: float = 0.5
    mt_weight: float = 0.5

    def normalised(self) -> "ConfidenceWeights":
        total = self.asr_weight + self.mt_weight
        if total <= 0:
            return ConfidenceWeights(0.5, 0.5)
        return ConfidenceWeights(self.asr_weight / total, self.mt_weight / total)


def composite_confidence(
    asr_confidence: float,
    mt_confidence: float,
    weights: ConfidenceWeights = ConfidenceWeights(),
) -> float:
    """Weighted combination of ASR and MT confidence, each already in [0, 1].

    A weighted geometric mean is used rather than an arithmetic mean: if either stage is very
    unsure, the composite is pulled down sharply, which is the desired behaviour for a tool that
    must signal "do not trust this output" to a community user (§4.5.1).
    """
    w = weights.normalised()
    a = _clip01(asr_confidence)
    m = _clip01(mt_confidence)
    eps = 1e-9
    log_score = w.asr_weight * math.log(a + eps) + w.mt_weight * math.log(m + eps)
    return _clip01(math.exp(log_score))


def confidence_band(score: float) -> str:
    """Human-facing band shown in the demo UI."""
    if score >= 0.66:
        return "high"
    if score >= 0.40:
        return "medium"
    return "low"
