"""Text metrics. Uses jiwer/sacrebleu when available; falls back to pure-python edit distance
so WER/CER can be computed (and the smoke test can run) without the ML stack installed.
"""
from __future__ import annotations

from typing import List, Sequence


def _levenshtein(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Classic DP edit distance over token sequences."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def wer(references: List[str], hypotheses: List[str]) -> float:
    """Word Error Rate (corpus-level). Prefers jiwer; falls back to a stdlib implementation."""
    try:
        import jiwer  # type: ignore

        return float(jiwer.wer(references, hypotheses))
    except ImportError:
        errors = total = 0
        for ref, hyp in zip(references, hypotheses):
            r, h = ref.split(), hyp.split()
            errors += _levenshtein(r, h)
            total += len(r)
        return errors / total if total else 0.0


def cer(references: List[str], hypotheses: List[str]) -> float:
    """Character Error Rate (corpus-level)."""
    try:
        import jiwer  # type: ignore

        return float(jiwer.cer(references, hypotheses))
    except ImportError:
        errors = total = 0
        for ref, hyp in zip(references, hypotheses):
            r, h = list(ref.replace(" ", "")), list(hyp.replace(" ", ""))
            errors += _levenshtein(r, h)
            total += len(r)
        return errors / total if total else 0.0


def bleu(references: List[str], hypotheses: List[str]) -> float:
    """Corpus BLEU via sacrebleu (raises a clear error if unavailable — no silent fallback)."""
    import sacrebleu  # type: ignore

    return float(sacrebleu.corpus_bleu(hypotheses, [references]).score)


def chrf(references: List[str], hypotheses: List[str]) -> float:
    """Corpus chrF via sacrebleu."""
    import sacrebleu  # type: ignore

    return float(sacrebleu.corpus_chrf(hypotheses, [references]).score)
