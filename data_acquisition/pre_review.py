"""Best-effort pre-review of cleaned Whisper drafts for the Tharu pipeline.

Takes the output of cleanup_drafts.py (which has quality labels and text_cleaned) and:
  1. Copies text_cleaned -> text for clean/review segments
  2. Assigns speaker_id per source file (default: 1 speaker per file)
  3. Clears hallucination/skip rows
  4. Adds pre_review_notes flagging what the human reviewer needs to check

The human reviewer then:
  - Fills dialect (chitwan/dangaura/kathariya)
  - Splits multi-speaker sources (change speaker_id where a second voice starts)
  - Spot-checks text for obvious Whisper errors
  - Sets reviewed=1

Reusable: run this every time after cleanup_drafts.py on new batches.

Usage:
  python -m data_acquisition.pre_review --input all_segments_cleaned.csv
  python -m data_acquisition.pre_review --input cleaned.csv --out pre_reviewed.csv
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Dict, List


def assign_speaker_ids(rows: List[Dict[str, str]]) -> Dict[str, str]:
    """Assign one speaker_id per unique source_file. Returns the mapping."""
    source_files = []
    seen = set()
    for r in rows:
        src = r.get("source_file", "").strip()
        if src and src not in seen:
            source_files.append(src)
            seen.add(src)

    mapping: Dict[str, str] = {}
    udaypur_n = tiktok_n = other_n = 0
    for src in source_files:
        name = src.lower()
        if "udaypur" in name or "youtubemp3free" in name:
            udaypur_n += 1
            mapping[src] = f"spk_u{udaypur_n:02d}"
        elif "snaptik" in name or "tiktok" in name:
            tiktok_n += 1
            mapping[src] = f"spk_tt{tiktok_n:02d}"
        else:
            other_n += 1
            mapping[src] = f"spk_x{other_n:02d}"
    return mapping


def pre_review(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Apply best-effort pre-review to cleaned draft rows."""
    speaker_map = assign_speaker_ids(rows)

    n_accepted = n_hallucination = n_skipped = 0

    for r in rows:
        quality = r.get("quality", "").strip()
        text_cleaned = r.get("text_cleaned", "").strip()
        source = r.get("source_file", "").strip()
        duration = float(r.get("duration_s", 0) or 0)
        notes: List[str] = []

        if quality in ("clean", "review") and text_cleaned and duration >= 0.5:
            r["text"] = text_cleaned
            r["speaker_id"] = speaker_map.get(source, "spk_unknown")
            r["reviewed"] = "0"
            r["source_type"] = r.get("source_type", "") or "youtube"
            notes.append("PRE-REVIEWED: text from text_cleaned")
            notes.append(f"CHECK: speaker_id={r['speaker_id']} (1 per source file)")
            notes.append("TODO: fill dialect (chitwan/dangaura/kathariya)")
            if len(text_cleaned) < 5:
                notes.append("WARNING: very short text")
            n_accepted += 1
        elif quality == "hallucination":
            r["text"] = ""
            r["speaker_id"] = ""
            r["reviewed"] = "0"
            notes.append("SKIP: hallucination — re-listen to recover")
            n_hallucination += 1
        else:
            r["text"] = ""
            r["speaker_id"] = ""
            r["reviewed"] = "0"
            notes.append(f"SKIP: quality={quality}")
            n_skipped += 1

        r["pre_review_notes"] = " | ".join(notes)

    return rows, n_accepted, n_hallucination, n_skipped, speaker_map


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Best-effort pre-review of cleaned Whisper drafts for Tharu."
    )
    ap.add_argument("--input", required=True,
                    help="Input CSV from cleanup_drafts.py (must have quality + text_cleaned columns)")
    ap.add_argument("--out", default=None,
                    help="Output CSV (default: <input>_pre_reviewed.csv)")
    args = ap.parse_args()

    inp = Path(args.input)
    with inp.open("r", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        raise SystemExit(f"No rows in {inp}")
    print(f"Loaded {len(rows)} segment(s) from {inp.name}")

    # Check required columns
    required = {"quality", "text_cleaned"}
    present = set(fieldnames)
    if not required.issubset(present):
        missing = required - present
        raise SystemExit(
            f"Missing columns: {missing}. Run cleanup_drafts.py first to produce these."
        )

    # Add pre_review_notes column
    if "pre_review_notes" not in fieldnames:
        fieldnames.append("pre_review_notes")

    # Process
    rows, n_accepted, n_hallucination, n_skipped, speaker_map = pre_review(rows)

    # Write output
    out_path = Path(args.out) if args.out else inp.with_name(inp.stem + "_pre_reviewed.csv")
    with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # Summary
    print(f"\n{'='*50}")
    print("PRE-REVIEW SUMMARY")
    print(f"{'='*50}")
    print(f"Total segments:     {len(rows)}")
    print(f"  Accepted (text filled):  {n_accepted}")
    print(f"  Hallucination (skip):    {n_hallucination}")
    print(f"  Other skip:              {n_skipped}")
    print()
    print("Speaker IDs assigned (1 per source file):")
    for source, spk in sorted(speaker_map.items(), key=lambda x: x[1]):
        count = sum(1 for r in rows if r.get("speaker_id") == spk)
        src_short = source[:60] + "..." if len(source) > 60 else source
        print(f"  {spk}  ({count:3d} segs)  {src_short}")
    print()
    print(f"Output: {out_path}")
    print()
    print("WHAT YOU NEED TO DO:")
    print("  1. Open the CSV in Excel")
    print("  2. Fill 'dialect' for each speaker (chitwan/dangaura/kathariya)")
    print("  3. If a source has multiple speakers, split the speaker_id")
    print("     (e.g. spk_u01 -> spk_u02 where the second voice starts)")
    print("  4. Spot-check 'text' — correct obvious errors")
    print("  5. Set reviewed=1 for rows you've verified")


if __name__ == "__main__":
    main()
