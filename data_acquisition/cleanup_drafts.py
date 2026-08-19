"""Pre-review cleanup of Whisper draft transcripts for the Tharu pipeline.

Detects and flags Whisper hallucinations (repeated words/phrases, impossibly long outputs),
cleans obvious garbage, flags out-of-vocabulary words against the NFDIN lexicon, and sorts
segments by quality so the human reviewer can start with the best drafts and skip the junk.

This script does NOT change real words — it only removes repetition artifacts and flags issues.
The original draft text is preserved in a `text_draft` column; cleaned text goes in `text_cleaned`.

Reusable: run this every time new Whisper drafts are produced.

Usage:
  python -m data_acquisition.cleanup_drafts --input all_segments_review.csv
  python -m data_acquisition.cleanup_drafts --input drafts.csv --lexicon data_acquisition/dictionary/out/lexicon.tsv
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Hallucination detection
# ---------------------------------------------------------------------------

def _collapse_repeated_words(text: str, max_repeats: int = 2) -> Tuple[str, bool]:
    """Collapse runs of the same word repeated more than max_repeats times.

    Returns (cleaned_text, was_hallucinated).
    e.g. "अपने अपने अपने अपने" -> "अपने अपने" with hallucinated=True
    """
    words = text.split()
    if len(words) <= max_repeats:
        return text, False

    cleaned: List[str] = []
    run_count = 1
    hallucinated = False

    for i, w in enumerate(words):
        if i > 0 and w == words[i - 1]:
            run_count += 1
            if run_count > max_repeats:
                hallucinated = True
                continue  # skip this repeat
        else:
            run_count = 1
        cleaned.append(w)

    return " ".join(cleaned), hallucinated


def _collapse_repeated_phrases(text: str) -> Tuple[str, bool]:
    """Detect repeated multi-word phrases (e.g. 'नुमाला सीद्या खाइक' repeated 20x).

    Uses a sliding window: if any 2-4 word phrase repeats 4+ times consecutively,
    collapse to one occurrence.
    """
    words = text.split()
    if len(words) < 8:
        return text, False

    hallucinated = False
    for phrase_len in (2, 3, 4):
        if len(words) < phrase_len * 4:
            continue
        i = 0
        new_words: List[str] = []
        while i < len(words):
            phrase = words[i:i + phrase_len]
            if len(phrase) < phrase_len:
                new_words.extend(phrase)
                break
            # count consecutive repeats of this phrase
            count = 1
            j = i + phrase_len
            while j + phrase_len <= len(words) and words[j:j + phrase_len] == phrase:
                count += 1
                j += phrase_len
            if count >= 4:
                hallucinated = True
                new_words.extend(phrase)  # keep one occurrence
                i = j  # skip past all repeats
            else:
                new_words.append(words[i])
                i += 1
        words = new_words

    return " ".join(words), hallucinated


def _collapse_repeated_csv_items(text: str) -> Tuple[str, bool]:
    """Detect comma-separated repetitions like 'आइ, आइ, आइ, आइ, ...' """
    # Check if more than 60% of the text is comma-separated repeats of the same token
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) < 5:
        return text, False

    counts = Counter(parts)
    most_common_token, most_common_count = counts.most_common(1)[0]
    if most_common_count / len(parts) >= 0.6:
        # Collapse: keep only distinct tokens in original order
        seen = set()
        unique = []
        for p in parts:
            if p not in seen:
                seen.add(p)
                unique.append(p)
        return ", ".join(unique), True

    return text, False


def _strip_repeated_punctuation(text: str) -> Tuple[str, bool]:
    """Collapse runs of repeated punctuation like ।।।।।।।।।।"""
    original = text
    text = re.sub(r"[।]{3,}", "।", text)
    text = re.sub(r"[\.]{3,}", "...", text)
    text = re.sub(r"[,]{2,}", ",", text)
    return text.strip(), text.strip() != original.strip()


def detect_hallucination(text: str, duration_s: float) -> Tuple[str, str]:
    """Return (cleaned_text, hallucination_type).

    hallucination_type is one of: 'none', 'word_repeat', 'phrase_repeat',
    'csv_repeat', 'length_ratio', 'punctuation_repeat', or combinations joined by '+'.
    """
    if not text or not text.strip():
        return text, "empty"

    flags: List[str] = []
    cleaned = text.strip()

    # 1. Comma-separated repetitions (check first, before word-level)
    cleaned, was_csv = _collapse_repeated_csv_items(cleaned)
    if was_csv:
        flags.append("csv_repeat")

    # 2. Repeated punctuation
    cleaned, was_punct = _strip_repeated_punctuation(cleaned)
    if was_punct:
        flags.append("punct_repeat")

    # 3. Repeated single words
    cleaned, was_word = _collapse_repeated_words(cleaned)
    if was_word:
        flags.append("word_repeat")

    # 4. Repeated multi-word phrases
    cleaned, was_phrase = _collapse_repeated_phrases(cleaned)
    if was_phrase:
        flags.append("phrase_repeat")

    # 5. Length ratio: if cleaned text is still suspiciously long for the duration
    #    Normal speech ~ 4-8 Devanagari chars/sec; >15 chars/sec is suspicious
    if duration_s > 0:
        chars_per_sec = len(cleaned.replace(" ", "")) / duration_s
        if chars_per_sec > 20:
            flags.append("length_ratio")

    return cleaned.strip(), "+".join(flags) if flags else "none"


# ---------------------------------------------------------------------------
# Quality classification
# ---------------------------------------------------------------------------

QUALITY_ORDER = {"clean": 0, "review": 1, "hallucination": 2, "skip": 3}


# OOV rate is a WEAK hallucination signal for Tharu and must not be the primary classifier.
# Measured on the 2026-07-28 UNESCO/pandemic drafts: median oov_rate was 0.73-0.78 across ALL rows,
# and 0.64-0.68 even among rows the structural detectors judged clean. Three reasons it runs high on
# perfectly correctable text:
#   1. The NFDIN lexicon is ~10.5k *headwords*; Tharu is morphologically rich, so inflected forms of
#      valid words legitimately miss.
#   2. Whisper renders Tharu with Nepali-ish spellings, so even correctly-heard words miss.
#   3. OOV correlates with segment LENGTH — more words means more chances to miss — so a threshold
#      near the median acts as a length filter, discarding the longest, most information-rich
#      segments while short fragments ("अब ने", oov=0.0) sail through as "clean".
# At the old 0.8 default this silently sent ~100 of 270 salvageable segments to the discard bucket.
# The default is therefore set to near-total-miss, and left tunable. Structural evidence (repeat
# patterns, impossible chars/sec) remains the real hallucination signal; oov_rate stays as an
# informational column to point the reviewer at suspect words.
DEFAULT_OOV_HALLUCINATION_THRESHOLD = 0.98


def classify_quality(
    text: str,
    duration_s: float,
    hallucination_type: str,
    oov_rate: Optional[float] = None,
    chars_per_sec: float = 0.0,
    oov_threshold: float = DEFAULT_OOV_HALLUCINATION_THRESHOLD,
) -> str:
    """Assign a quality label to guide the reviewer."""
    if duration_s < 0.5:
        return "skip"
    if not text or text.startswith("ERROR:"):
        return "skip"
    if hallucination_type not in ("none", "punct_repeat"):
        return "hallucination"
    # Only near-total dictionary miss counts as evidence of garbage on its own (see note above).
    if oov_rate is not None and oov_rate >= oov_threshold:
        return "hallucination"
    if 1 < chars_per_sec < 15 and hallucination_type == "none":
        return "clean"
    return "review"


# ---------------------------------------------------------------------------
# Main processing
# ---------------------------------------------------------------------------

def process_rows(
    rows: List[Dict[str, str]],
    known_vocab: Optional[Set[str]] = None,
    oov_threshold: float = DEFAULT_OOV_HALLUCINATION_THRESHOLD,
) -> List[Dict[str, str]]:
    """Process draft rows: detect hallucinations, clean text, flag OOV, classify quality."""
    _flag_oov = None
    if known_vocab is not None:
        from data_acquisition.dictionary.oov import flag_oov as _flag_oov

    for r in rows:
        text = r.get("text", "") or ""
        duration_s = float(r.get("duration_s", 0) or 0)

        # Preserve original draft
        r["text_draft"] = text

        # Detect and clean hallucinations
        cleaned, hall_type = detect_hallucination(text, duration_s)
        r["text_cleaned"] = cleaned
        r["hallucination_type"] = hall_type

        # Chars per second
        cps = len(cleaned.replace(" ", "")) / max(duration_s, 0.1) if cleaned else 0.0
        r["chars_per_sec"] = round(cps, 1)

        # OOV flagging (if lexicon available)
        oov_rate = None
        if _flag_oov is not None and cleaned:
            oov_tokens, annotated, rate = _flag_oov(cleaned, known_vocab)
            r["oov_count"] = len(oov_tokens)
            r["oov_rate"] = rate
            r["text_flagged"] = annotated
            oov_rate = rate

        # Quality classification
        r["quality"] = classify_quality(cleaned, duration_s, hall_type, oov_rate, cps,
                                        oov_threshold=oov_threshold)

    # Sort: clean first, then review, then hallucination, then skip
    # Within each group, sort by oov_rate ascending (best first)
    rows.sort(key=lambda r: (
        QUALITY_ORDER.get(r["quality"], 1),
        float(r.get("oov_rate", 0.0)),
    ))

    return rows


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Pre-review cleanup of Whisper draft transcripts for Tharu."
    )
    ap.add_argument("--input", required=True, help="Input CSV with draft transcripts")
    ap.add_argument("--lexicon", default=None,
                    help="NFDIN lexicon TSV for OOV flagging (from extract_dictionary.py)")
    ap.add_argument("--out", default=None,
                    help="Output CSV (default: <input>_cleaned.csv)")
    ap.add_argument("--oov-threshold", type=float, default=DEFAULT_OOV_HALLUCINATION_THRESHOLD,
                    help=(f"oov_rate at/above which a row is called hallucination on OOV alone "
                          f"(default {DEFAULT_OOV_HALLUCINATION_THRESHOLD}). Keep this HIGH: Tharu "
                          f"drafts run 0.6-0.8 OOV even when correctable, so a low value silently "
                          f"discards good long segments. See note above classify_quality()."))
    ap.add_argument("--no-sort", action="store_true",
                    help="Keep original row order instead of sorting by quality")
    args = ap.parse_args()

    # Load input
    inp = Path(args.input)
    with inp.open("r", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        original_cols = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        raise SystemExit(f"No rows in {inp}")
    print(f"Loaded {len(rows)} segment(s) from {inp.name}")

    # Load lexicon if available
    known_vocab = None
    if args.lexicon:
        lex_path = Path(args.lexicon)
        if lex_path.exists():
            from data_acquisition.dictionary.oov import load_known_vocab
            known_vocab = load_known_vocab(lex_path)
            print(f"Loaded {len(known_vocab)} known word-forms from {lex_path.name}")
        else:
            print(f"Lexicon not found at {lex_path} — skipping OOV flagging")

    # Process
    rows = process_rows(rows, known_vocab, oov_threshold=args.oov_threshold)

    # Unsort if requested
    if args.no_sort:
        rows.sort(key=lambda r: r.get("utterance_id", ""))

    # Build output fieldnames: original columns + new columns
    new_cols = ["text_draft", "text_cleaned", "hallucination_type", "chars_per_sec", "quality"]
    if known_vocab is not None:
        new_cols.extend(["oov_count", "oov_rate", "text_flagged"])
    fieldnames = original_cols + [c for c in new_cols if c not in original_cols]

    # Write output
    out_path = Path(args.out) if args.out else inp.with_name(inp.stem + "_cleaned.csv")
    with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # Summary
    quality_counts = Counter(r["quality"] for r in rows)
    print(f"\n{'='*50}")
    print(f"CLEANUP SUMMARY")
    print(f"{'='*50}")
    print(f"Total segments:    {len(rows)}")
    for q in ("clean", "review", "hallucination", "skip"):
        n = quality_counts.get(q, 0)
        pct = 100 * n / len(rows) if rows else 0
        print(f"  {q:15s}  {n:4d}  ({pct:.0f}%)")

    hall_counts = Counter(r["hallucination_type"] for r in rows if r["hallucination_type"] != "none")
    if hall_counts:
        print(f"\nHallucination types detected:")
        for ht, n in hall_counts.most_common():
            print(f"  {ht}: {n}")

    print(f"\nOutput: {out_path}")
    print(f"\nREVIEW WORKFLOW:")
    print(f"  1. Open {out_path.name} in Excel/Google Sheets")
    print(f"  2. Rows are sorted: clean -> review -> hallucination -> skip")
    print(f"  3. For 'clean'/'review' rows: correct text_cleaned -> copy to 'text'")
    print(f"  4. Fill speaker_id, dialect, set reviewed=1")
    print(f"  5. Skip/delete 'hallucination' and 'skip' rows (or re-listen and fix)")


if __name__ == "__main__":
    main()
