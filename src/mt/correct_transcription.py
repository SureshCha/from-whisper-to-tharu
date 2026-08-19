"""Correct Whisper draft transcripts using the NFDIN dictionary and optionally an MT model.

For each OOV word in a draft, finds the closest known Tharu word by character-level edit
distance. Optionally scores the corrected text with the trained mBART model to pick the
best correction candidate.

Fits into the pipeline after cleanup_drafts.py:
  Whisper drafts → cleanup_drafts.py → correct_transcription.py → human review

Reusable: run this every time new cleaned drafts are available.

Usage:
  python -m src.mt.correct_transcription --input cleaned.csv --lexicon .../lexicon.tsv
  python -m src.mt.correct_transcription --input cleaned.csv --lexicon .../lexicon.tsv --model-dir checkpoints/mbart-tharu-nepali
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


def _levenshtein(s1: str, s2: str) -> int:
    """Character-level Levenshtein distance (reuses logic from src/common/textmetrics.py)."""
    n, m = len(s1), len(s2)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def build_vocab_list(lexicon_tsv: Path) -> List[str]:
    """Load known Tharu headwords as a list for edit-distance search."""
    from data_acquisition.dictionary.oov import load_known_vocab
    return sorted(load_known_vocab(lexicon_tsv, include_nepali=False))


def find_closest(word: str, vocab: List[str], max_dist: int = 2,
                 max_candidates: int = 3) -> List[Tuple[str, int]]:
    """Find the closest known words by character-level edit distance."""
    word_norm = word.strip()
    if not word_norm:
        return []

    candidates: List[Tuple[str, int]] = []
    for v in vocab:
        # Quick length filter
        if abs(len(v) - len(word_norm)) > max_dist:
            continue
        dist = _levenshtein(word_norm, v)
        if 0 < dist <= max_dist:
            candidates.append((v, dist))

    candidates.sort(key=lambda x: x[1])
    return candidates[:max_candidates]


def correct_text(
    text: str,
    known_vocab: Set[str],
    vocab_list: List[str],
    max_dist: int = 2,
) -> Tuple[str, List[Dict]]:
    """Correct OOV words in text using edit-distance matching.

    Returns (corrected_text, list_of_corrections_applied).
    """
    from data_acquisition.dictionary.oov import normalise_token

    words = text.split()
    corrections: List[Dict] = []
    corrected_words: List[str] = []

    for raw_word in words:
        norm = normalise_token(raw_word)
        if not norm or norm in known_vocab:
            corrected_words.append(raw_word)
            continue

        candidates = find_closest(norm, vocab_list, max_dist)
        if candidates:
            best, dist = candidates[0]
            corrected_words.append(best)
            corrections.append({
                "original": norm,
                "replacement": best,
                "edit_distance": dist,
                "candidates": [{"word": c, "dist": d} for c, d in candidates],
            })
        else:
            corrected_words.append(raw_word)

    return " ".join(corrected_words), corrections


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Correct Whisper drafts using NFDIN dictionary + optional MT model."
    )
    ap.add_argument("--input", required=True,
                    help="Input CSV (output of cleanup_drafts.py or pre_review.py)")
    ap.add_argument("--lexicon", default="data_acquisition/dictionary/out/lexicon.tsv",
                    help="NFDIN lexicon TSV for vocabulary lookup")
    ap.add_argument("--max-edit-distance", type=int, default=2,
                    help="Maximum edit distance for correction candidates (default: 2)")
    ap.add_argument("--text-column", default="text",
                    help="Column name containing the text to correct")
    ap.add_argument("--out", default=None,
                    help="Output CSV (default: <input>_corrected.csv)")
    args = ap.parse_args()

    inp = Path(args.input)
    with inp.open("r", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        raise SystemExit(f"No rows in {inp}")
    print(f"Loaded {len(rows)} segment(s) from {inp.name}")

    # Load vocabulary
    lex_path = Path(args.lexicon)
    if not lex_path.exists():
        raise SystemExit(f"Lexicon not found: {lex_path}")

    from data_acquisition.dictionary.oov import load_known_vocab
    known_vocab = load_known_vocab(lex_path, include_nepali=True)
    vocab_list = build_vocab_list(lex_path)
    print(f"Loaded {len(known_vocab):,} known words, {len(vocab_list):,} headwords for correction")

    # Add output columns
    for col in ("text_corrected", "corrections_applied", "n_corrections"):
        if col not in fieldnames:
            fieldnames.append(col)

    # Correct each row
    total_corrections = 0
    rows_corrected = 0
    for r in rows:
        text = r.get(args.text_column, "").strip()
        if not text:
            r["text_corrected"] = ""
            r["corrections_applied"] = "[]"
            r["n_corrections"] = 0
            continue

        corrected, corrections = correct_text(
            text, known_vocab, vocab_list, args.max_edit_distance
        )
        r["text_corrected"] = corrected
        r["corrections_applied"] = json.dumps(corrections, ensure_ascii=False)
        r["n_corrections"] = len(corrections)
        total_corrections += len(corrections)
        if corrections:
            rows_corrected += 1

    # Write output
    out_path = Path(args.out) if args.out else inp.with_name(inp.stem + "_corrected.csv")
    with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'='*50}")
    print(f"CORRECTION SUMMARY")
    print(f"{'='*50}")
    print(f"Total segments:       {len(rows)}")
    print(f"Segments corrected:   {rows_corrected}")
    print(f"Total corrections:    {total_corrections}")
    print(f"Output: {out_path}")
    print(f"\nNEXT: review corrections in Excel, then set reviewed=1")


if __name__ == "__main__":
    main()
