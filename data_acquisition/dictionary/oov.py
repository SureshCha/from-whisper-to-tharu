"""Flag out-of-dictionary words in a draft transcript, to focus a reviewer on likely errors.

Pure stdlib. Loads the extracted NFDIN lexicon (lexicon.tsv) and builds a known-vocabulary set from
the Tharu headwords and, by default, the Nepali glosses too (so that ordinary Nepali words a draft
might contain are not all flagged — only tokens that are neither known Tharu nor known Nepali, which
are the likeliest genuine mis-recognitions). It only FLAGS; it never rewrites the text.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import List, Set, Tuple

# Devanagari letters block; we keep matras/halant within a token and strip everything else at edges.
_DEV = r"ऀ-ॿ"
_TOKEN_STRIP = re.compile(rf"^[^{_DEV}A-Za-z0-9]+|[^{_DEV}A-Za-z0-9]+$")
_SPLIT = re.compile(r"\s+")


def normalise_token(tok: str) -> str:
    tok = tok.strip()
    tok = _TOKEN_STRIP.sub("", tok)
    # drop zero-width joiners/non-joiners that vary by input method
    return tok.replace("‌", "").replace("‍", "")


def load_known_vocab(lexicon_tsv: str | Path, include_nepali: bool = True) -> Set[str]:
    """Return the set of known word-forms from the dictionary (Tharu headwords [+ Nepali glosses])."""
    known: Set[str] = set()
    with Path(lexicon_tsv).open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            hw = normalise_token(row.get("headword", ""))
            if hw:
                known.add(hw)
            if include_nepali:
                for part in re.split(r"[,/;]", row.get("nepali_gloss", "")):
                    for w in _SPLIT.split(part.strip()):
                        w = normalise_token(w)
                        if w:
                            known.add(w)
    return known


def flag_oov(text: str, known: Set[str]) -> Tuple[List[str], str, float]:
    """Return (oov_tokens, annotated_text, oov_rate).

    annotated_text wraps each out-of-vocabulary token in guillemets, e.g. «word», so a reviewer can
    scan straight to the suspicious words. oov_rate is oov_tokens / total word tokens.
    """
    raw = _SPLIT.split(text.strip()) if text.strip() else []
    oov: List[str] = []
    annotated: List[str] = []
    n_words = 0
    for raw_tok in raw:
        norm = normalise_token(raw_tok)
        if not norm:
            annotated.append(raw_tok)
            continue
        n_words += 1
        if norm in known:
            annotated.append(raw_tok)
        else:
            oov.append(norm)
            annotated.append(f"«{raw_tok}»")
    rate = (len(oov) / n_words) if n_words else 0.0
    return oov, " ".join(annotated), round(rate, 3)
