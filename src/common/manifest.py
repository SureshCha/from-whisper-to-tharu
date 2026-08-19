"""Corpus manifest: one JSON object per utterance. Pure stdlib so it is always importable."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional


@dataclass
class Utterance:
    """A single transcribed audio segment in the Tharu corpus."""

    utterance_id: str
    audio_path: str
    text: str                     # human-verified Tharu transcript (Devanagari)
    speaker_id: str
    dialect: str                  # chitwan | dangaura | kathariya
    source_type: str              # broadcast | youtube | archive | volunteer | cultural_event
    duration_s: float = 0.0
    nepali_text: Optional[str] = None   # parallel Nepali, when available (feeds MT corpus)
    reviewed: bool = False        # only reviewed rows are eligible for train/test (§4.2 Stage 4)
    start_s: Optional[float] = None     # offset within the original source recording, if known
    end_s: Optional[float] = None       # (set by data_acquisition/cut_segments.py; provenance only —
                                          # audio_path already points at the cut per-utterance file)
    split: Optional[str] = None   # train | val | test, set by partitioning
    extra: Dict[str, str] = field(default_factory=dict)


def write_manifest(records: Iterable[Utterance], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_manifest(path: str | Path) -> List[Utterance]:
    path = Path(path)
    out: List[Utterance] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            out.append(Utterance(**json.loads(line)))
    return out


def assert_speaker_independent(
    train: List[Utterance], val: List[Utterance], test: List[Utterance]
) -> None:
    """Hard guarantee that no speaker leaks across splits (§3.3.2). Raises on violation."""
    s_train = {u.speaker_id for u in train}
    s_val = {u.speaker_id for u in val}
    s_test = {u.speaker_id for u in test}
    leaks = (s_train & s_test) | (s_train & s_val) | (s_val & s_test)
    if leaks:
        raise AssertionError(
            f"Speaker-independence violated: {sorted(leaks)} appear in more than one split"
        )
