"""Speaker-independent, dialect-stratified partitioning (thesis §3.3.2 / §4.2 Stage 5).

Pure stdlib. The unit of assignment is the *speaker*, never the utterance, so a speaker's
recordings always land entirely in one split. Within each dialect, speakers are greedily packed
toward the target test/val fractions (by total duration) so dialect proportions stay comparable.
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Tuple

from .manifest import Utterance, assert_speaker_independent


def _speaker_durations(records: List[Utterance]) -> Dict[str, float]:
    dur: Dict[str, float] = defaultdict(float)
    for u in records:
        dur[u.speaker_id] += max(u.duration_s, 0.0) or 1.0  # fall back to count if durations absent
    return dur


def partition_speaker_independent(
    records: List[Utterance],
    test_frac: float = 0.15,
    val_frac: float = 0.10,
    stratify_by: str = "dialect",
    seed: int = 42,
) -> Tuple[List[Utterance], List[Utterance], List[Utterance]]:
    """Return (train, val, test) with no speaker shared across splits.

    Assignment is greedy per stratum: speakers (shuffled deterministically) are added to the
    test bucket until it reaches ``test_frac`` of that stratum's duration, then to val, then the
    rest to train. This keeps dialect balance while guaranteeing speaker-independence.
    """
    rng = random.Random(seed)
    by_speaker: Dict[str, List[Utterance]] = defaultdict(list)
    speaker_stratum: Dict[str, str] = {}
    for u in records:
        by_speaker[u.speaker_id].append(u)
        speaker_stratum[u.speaker_id] = getattr(u, stratify_by)

    dur = _speaker_durations(records)
    strata: Dict[str, List[str]] = defaultdict(list)
    for spk, stratum in speaker_stratum.items():
        strata[stratum].append(spk)

    train_ids: List[str] = []
    val_ids: List[str] = []
    test_ids: List[str] = []

    for stratum, speakers in sorted(strata.items()):
        speakers = sorted(speakers)            # deterministic base order
        rng.shuffle(speakers)
        total = sum(dur[s] for s in speakers)
        test_target = total * test_frac
        val_target = total * val_frac
        acc_test = acc_val = 0.0
        for spk in speakers:
            d = dur[spk]
            if acc_test < test_target and len(speakers) > 2:
                test_ids.append(spk)
                acc_test += d
            elif acc_val < val_target and len(speakers) > 2:
                val_ids.append(spk)
                acc_val += d
            else:
                train_ids.append(spk)

    def collect(ids: List[str]) -> List[Utterance]:
        out: List[Utterance] = []
        for spk in ids:
            for u in by_speaker[spk]:
                u.split = (
                    "test" if spk in set(test_ids)
                    else "val" if spk in set(val_ids)
                    else "train"
                )
                out.append(u)
        return out

    train = collect(train_ids)
    val = collect(val_ids)
    test = collect(test_ids)

    assert_speaker_independent(train, val, test)
    return train, val, test
