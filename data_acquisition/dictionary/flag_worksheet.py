"""Add out-of-dictionary flags to a transcription worksheet (no GPU needed).

Reads a worksheet CSV that already has a `text` column (e.g. the Whisper-medium drafts), checks each
word against the NFDIN lexicon, and adds three columns to help the reviewer: `oov_count`, `oov_rate`,
and `text_flagged` (the draft with out-of-dictionary words wrapped in guillemets, e.g. «word»).

It changes nothing in `text` itself — only adds reviewer aids. Sort by `oov_rate` descending to find
the segments most likely to need heavy correction.

Usage:
  python -m data_acquisition.dictionary.flag_worksheet \
      --worksheet udaypur_program_segments_drafts.csv \
      --lexicon data_acquisition/dictionary/out/lexicon.tsv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .oov import load_known_vocab, flag_oov


def main() -> None:
    ap = argparse.ArgumentParser(description="Flag out-of-dictionary words in a worksheet's drafts.")
    ap.add_argument("--worksheet", required=True)
    ap.add_argument("--lexicon", default="data_acquisition/dictionary/out/lexicon.tsv")
    ap.add_argument("--tharu-only", action="store_true",
                    help="flag against Tharu headwords only (also flags Nepali substitutions)")
    ap.add_argument("--out", default=None, help="default: <worksheet>_flagged.csv")
    args = ap.parse_args()

    known = load_known_vocab(args.lexicon, include_nepali=not args.tharu_only)
    print(f"Loaded {len(known)} known word-forms from {args.lexicon}")

    ws = Path(args.worksheet)
    with ws.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"No rows in {ws}")

    fields = list(rows[0].keys())
    for c in ("oov_count", "oov_rate", "text_flagged"):
        if c not in fields:
            fields.append(c)

    flagged_words = 0
    for r in rows:
        oov, annotated, rate = flag_oov(r.get("text", ""), known)
        r["oov_count"] = len(oov)
        r["oov_rate"] = rate
        r["text_flagged"] = annotated
        flagged_words += len(oov)

    out = Path(args.out) if args.out else ws.with_name(ws.stem + "_flagged.csv")
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Flagged {flagged_words} out-of-dictionary word(s) across {len(rows)} segments -> {out}")
    print("Tip: sort by oov_rate (high → low) to triage the segments needing the most correction.")


if __name__ == "__main__":
    main()
