"""Parallel corpus loading for MT (thesis §4.4), direction-aware.

TSV format on disk is always **Tharu first**: `tharu<TAB>other[<TAB>split]`, where `other` is the
Nepali or English side (this is what `data_acquisition/build_mt_corpus.py` writes). A single file
therefore serves both translation directions; which side becomes the model's input is decided by
the config's `direction` field, not by a second copy of the data.

`direction` is written as `<source>_to_<target>`, e.g.:
    tharu_to_nepali   (forward — the thesis-evaluated direction, H2)
    tharu_to_english  (forward)
    nepali_to_tharu   (reverse — generates Tharu)
    english_to_tharu  (reverse — generates Tharu)

Exactly one side must be `tharu`; `load_pairs` swaps the columns when Tharu is the target.

Split assignment is deliberately keyed on the **Tharu** column in both directions, so a given pair
lands in the same split no matter which way it is being translated. Without this, the same sentence
pair could sit in reverse-train and forward-test simultaneously, which would quietly contaminate
any round-trip/pivot comparison between the two directions.

Pure stdlib so the smoke test can exercise split logic offline.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

THARU = "tharu"


@dataclass
class Pair:
    """One training pair, already oriented for the configured direction."""

    source: str          # what the model reads
    target: str          # what the model must generate
    split: str = "train"
    tharu: str = ""      # the Tharu side, whichever end it is on (provenance + stable split key)


def parse_direction(direction: str) -> Tuple[str, str]:
    """Split '<source>_to_<target>' into its two language names, validating the Tharu side.

    Raises ValueError on a malformed direction or one that does not involve Tharu, so a typo in a
    config fails loudly at load time rather than silently training the wrong way round.
    """
    src, sep, tgt = direction.strip().lower().partition("_to_")
    if not sep or not src or not tgt:
        raise ValueError(
            f"direction must look like '<source>_to_<target>' (e.g. 'tharu_to_nepali'), got {direction!r}"
        )
    if (src == THARU) == (tgt == THARU):
        raise ValueError(
            f"direction {direction!r} must have Tharu on exactly one side "
            f"(got source={src!r}, target={tgt!r})"
        )
    return src, tgt


def direction_is_reversed(direction: str) -> bool:
    """True when Tharu is the TARGET, i.e. the model generates Tharu (reverse direction)."""
    _src, tgt = parse_direction(direction)
    return tgt == THARU


def _hash_split(text: str, val_frac: float = 0.05, test_frac: float = 0.05) -> str:
    bucket = int(hashlib.sha1(text.encode("utf-8")).hexdigest(), 16) % 1000 / 1000.0
    if bucket < test_frac:
        return "test"
    if bucket < test_frac + val_frac:
        return "val"
    return "train"


def load_pairs(tsv_path: str | Path, reverse: bool = False) -> List[Pair]:
    """Load pairs from a `tharu<TAB>other[<TAB>split]` TSV.

    reverse=False -> source=Tharu,  target=other  (translating out of Tharu)
    reverse=True  -> source=other,  target=Tharu  (generating Tharu)
    """
    pairs: List[Pair] = []
    for line in Path(tsv_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) < 2:
            continue
        tharu, other = cols[0].strip(), cols[1].strip()
        if not tharu or not other:
            continue
        # Split is keyed on the Tharu side in BOTH directions (see module docstring).
        split = cols[2].strip() if len(cols) >= 3 and cols[2].strip() else _hash_split(tharu)
        src, tgt = (other, tharu) if reverse else (tharu, other)
        pairs.append(Pair(source=src, target=tgt, split=split, tharu=tharu))
    return pairs


def load_pairs_for_config(cfg: dict) -> List[Pair]:
    """Load the parallel corpus oriented according to the config's `direction` field."""
    return load_pairs(cfg["parallel_corpus"], reverse=direction_is_reversed(cfg["direction"]))


def by_split(pairs: List[Pair]) -> Dict[str, List[Pair]]:
    out: Dict[str, List[Pair]] = {"train": [], "val": [], "test": []}
    for p in pairs:
        out.setdefault(p.split, []).append(p)
    return out
