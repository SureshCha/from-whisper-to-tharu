"""Bootstrap confidence intervals and paired significance tests for corpus-level metrics.

Implements the statistical procedure described in thesis §3.4: 95% CIs by bootstrap resampling over
test utterances (1,000 resamples), and a paired bootstrap test for system comparisons (Whisper vs
MMS) and between-dialect differences. Pure stdlib so it runs in the smoke test without the ML stack.
"""
from __future__ import annotations

import random
from typing import Callable, List, Sequence, Tuple


def bootstrap_ci(
    n_items: int,
    compute_metric: Callable[[List[int]], float],
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return (point_estimate, lo, hi) for a corpus-level metric.

    `compute_metric(indices)` recomputes the metric over the given item indices (e.g. corpus WER over
    a resampled set of utterances). Resampling is at the item level with replacement, which is the
    correct unit for corpus-level error rates.
    """
    if n_items == 0:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    all_idx = list(range(n_items))
    point = compute_metric(all_idx)
    stats: List[float] = []
    for _ in range(n_resamples):
        sample = [rng.randrange(n_items) for _ in range(n_items)]
        stats.append(compute_metric(sample))
    stats.sort()
    lo_q = (1.0 - ci) / 2.0
    hi_q = 1.0 - lo_q
    lo = stats[max(0, int(lo_q * len(stats)) - 1)]
    hi = stats[min(len(stats) - 1, int(hi_q * len(stats)))]
    return point, lo, hi


def paired_bootstrap_pvalue(
    n_items: int,
    metric_a: Callable[[List[int]], float],
    metric_b: Callable[[List[int]], float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> float:
    """Two-sided paired bootstrap p-value for H0: metric_a == metric_b on the same items.

    Both systems are evaluated on each resampled set; the p-value is the fraction of resamples in
    which the sign of (a - b) differs from the observed sign (doubled, two-sided). Lower = stronger
    evidence of a real difference.
    """
    if n_items == 0:
        return 1.0
    rng = random.Random(seed)
    observed = metric_a(list(range(n_items))) - metric_b(list(range(n_items)))
    if observed == 0:
        return 1.0
    crossings = 0
    for _ in range(n_resamples):
        sample = [rng.randrange(n_items) for _ in range(n_items)]
        diff = metric_a(sample) - metric_b(sample)
        if (diff > 0) != (observed > 0):
            crossings += 1
    return min(1.0, 2.0 * crossings / n_resamples)


def wer_over(references: Sequence[str], hypotheses: Sequence[str]):
    """Return a compute_metric closure giving corpus WER (%) over a set of item indices."""
    from .textmetrics import wer

    def _fn(indices: List[int]) -> float:
        return 100.0 * wer([references[i] for i in indices], [hypotheses[i] for i in indices])

    return _fn


def cer_over(references: Sequence[str], hypotheses: Sequence[str]):
    from .textmetrics import cer

    def _fn(indices: List[int]) -> float:
        return 100.0 * cer([references[i] for i in indices], [hypotheses[i] for i in indices])

    return _fn
