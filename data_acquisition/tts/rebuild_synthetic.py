"""Audit the TTS-augmented corpus by text provenance and rebuild it with only usable rows.

Why this exists
---------------
`generate_synthetic.py` synthesises audio for whatever sentences it is given and writes every row
with `reviewed=1` hardcoded. That collapsed two things the thesis keeps deliberately separate:

  * whether a WAV exists  (always true — TTS cannot fail to produce audio)
  * whether the TEXT LABEL was ever read by a human  (the §4.2 Stage-4 gate)

Because the sentence file mixed human-verified transcripts with PDF text recovered from the legacy
Preeti font encoding, machine-pivot-translated FLORES sentences, and Bible narratives, a large
fraction of the resulting training labels were orthographically impossible Devanagari — while still
carrying `reviewed=1`, which is what the whole pipeline trusts.

This script separates them again. It attributes every synthetic row to the corpus its text came
from, validates the text with `text_quality.check`, and emits two corpora so the augmentation can
be evaluated as a controlled experiment rather than assumed to help:

  data/metadata.realonly.csv    Run A (control)  — human-recorded speech only
  data/metadata.augmented.csv   Run B (treatment) — Run A + synthetic rows that pass both filters

`reviewed` is set honestly: a synthetic row is `reviewed=1` only if its TEXT originated in a
human-verified transcript. Text nobody ever read gets `reviewed=0` and is therefore excluded by
`run_all.py`'s existing gate without any further change.

This script NEVER overwrites data/metadata.csv.

Usage:
  python -m data_acquisition.tts.rebuild_synthetic --audit
  python -m data_acquisition.tts.rebuild_synthetic --build
  python -m data_acquisition.tts.rebuild_synthetic --build --allow-origins real_speech,chapter_pdf
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from .text_quality import check  # noqa: E402

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent

METADATA = _REPO / "data" / "metadata.csv"
AUDIT_CSV = _REPO / "data" / "synthetic_audit.csv"
REALONLY = _REPO / "data" / "metadata.realonly.csv"
AUGMENTED = _REPO / "data" / "metadata.augmented.csv"

METADATA_FIELDS = [
    "utterance_id", "audio_path", "text", "speaker_id", "dialect",
    "source_type", "duration_s", "nepali_text", "reviewed", "start_s", "end_s",
]

# Origins whose text passed through a human reviewer. Only these may carry reviewed=1.
HUMAN_VERIFIED_ORIGINS = {"real_speech", "education_reviewed"}

# Most-trusted first: a sentence present in several sources is attributed to the best one.
ORIGIN_PRIORITY = [
    "real_speech",          # transcripts a bilingual reviewer corrected and signed off
    "education_reviewed",   # reviewed interview transcripts
    "pivot_flores",         # FLORES sentences machine-pivoted into approximate Tharu
    "chitwania_bible",      # Bible narratives (check licensing before use)
    "chapter_pdf",          # linguistics thesis tables, legacy Preeti font
]


def _read_metadata() -> List[dict]:
    with METADATA.open(encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _build_origin_index(rows: List[dict]) -> Dict[str, str]:
    """Map each known source sentence -> origin label, best origin winning."""
    from . import extract_tts_sentences as E

    sources: Dict[str, List[str]] = {
        "real_speech": [r["text"] for r in rows if r.get("source_type") != "synthetic"],
        "education_reviewed": E.load_education(),
        "pivot_flores": E.load_pivot(),
        "chitwania_bible": E.load_chitwania(),
        "chapter_pdf": E.load_chapter_pdf()[0],
    }
    for name, lst in sources.items():
        print(f"  source {name:<20} {len(lst):>6} sentences")

    index: Dict[str, str] = {}
    for origin in ORIGIN_PRIORITY:            # best first; setdefault keeps the best
        for s in sources.get(origin, []):
            index.setdefault(s.strip(), origin)
    return index


def audit() -> List[dict]:
    rows = _read_metadata()
    synthetic = [r for r in rows if r.get("source_type") == "synthetic"]
    if not synthetic:
        raise SystemExit(f"No synthetic rows found in {METADATA}.")

    print(f"Indexing text sources for {len(synthetic)} synthetic rows…")
    index = _build_origin_index(rows)

    records = []
    for r in synthetic:
        text = (r.get("text") or "").strip()
        origin = index.get(text, "unmatched")
        ok, reasons = check(text)
        records.append({
            "utterance_id": r["utterance_id"],
            "origin": origin,
            "valid": "1" if ok else "0",
            "reasons": ";".join(reasons),
            "human_verified_text": "1" if origin in HUMAN_VERIFIED_ORIGINS else "0",
            "n_words": str(len(text.split())),
            "text": text,
        })

    AUDIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_CSV.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
    print(f"\nWrote {AUDIT_CSV.relative_to(_REPO)}")
    _report(records)
    return records


def _report(records: List[dict]) -> None:
    total = len(records)
    by_origin: Dict[str, List[dict]] = defaultdict(list)
    for r in records:
        by_origin[r["origin"]].append(r)

    print(f"\n{'origin':<22}{'rows':>7}{'valid':>8}{'invalid':>9}{'invalid%':>10}{'human-txt':>11}")
    print("-" * 67)
    for origin in ORIGIN_PRIORITY + ["unmatched"]:
        grp = by_origin.get(origin)
        if not grp:
            continue
        valid = sum(1 for r in grp if r["valid"] == "1")
        bad = len(grp) - valid
        hv = "yes" if origin in HUMAN_VERIFIED_ORIGINS else "no"
        print(f"{origin:<22}{len(grp):>7}{valid:>8}{bad:>9}{100*bad/len(grp):>9.1f}%{hv:>11}")
    tv = sum(1 for r in records if r["valid"] == "1")
    print("-" * 67)
    print(f"{'TOTAL':<22}{total:>7}{tv:>8}{total-tv:>9}{100*(total-tv)/total:>9.1f}%")

    reasons = Counter(x for r in records if r["reasons"] for x in r["reasons"].split(";"))
    print("\nrejection reasons:")
    for k, v in reasons.most_common():
        print(f"  {k:<20}{v:>6}")


def _normalise(text: str) -> str:
    """Whitespace- and punctuation-insensitive key for comparing two transcripts."""
    import re as _re
    return _re.sub(r"[\s।.,?!\-–—:;\"'()]+", "", text or "")


def heldout_texts(manifest_dir: Path) -> set:
    """Every transcript appearing in the val/test manifests of a reference split.

    Synthesising a held-out sentence puts that exact target string into training as a label. The
    audio differs (TTS voice vs. real speaker) so no audio-level leakage check catches it, and the
    speaker-independence assertion passes too — the synthetic speaker is genuinely train-only. The
    model still gets to memorise the reference text, which inflates test WER arbitrarily.
    """
    import json
    texts = set()
    for split in ("val", "test"):
        p = manifest_dir / f"{split}.jsonl"
        if not p.exists():
            raise SystemExit(f"{p} not found — build the control split first with\n"
                             f"  python -m src.data_prep.run_all --config configs/data_realonly.yaml")
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                texts.add(_normalise(json.loads(line)["text"]))
    return texts


def build(allow_origins: List[str], force_reviewed: bool, heldout_dir: Path | None) -> None:
    if not AUDIT_CSV.exists():
        raise SystemExit(f"{AUDIT_CSV} not found — run with --audit first.")
    with AUDIT_CSV.open(encoding="utf-8-sig") as fh:
        audit_rows = {r["utterance_id"]: r for r in csv.DictReader(fh)}

    rows = _read_metadata()
    real = [r for r in rows if r.get("source_type") != "synthetic"]

    heldout = heldout_texts(heldout_dir) if heldout_dir else set()
    if heldout:
        print(f"held-out transcripts loaded from {heldout_dir}: {len(heldout)}")

    kept, dropped = [], Counter()
    for r in rows:
        if r.get("source_type") != "synthetic":
            continue
        a = audit_rows.get(r["utterance_id"])
        if a is None:
            dropped["not_in_audit"] += 1
            continue
        if a["origin"] not in allow_origins:
            dropped[f"origin:{a['origin']}"] += 1
            continue
        if a["valid"] != "1":
            dropped["invalid_text"] += 1
            continue
        if heldout and _normalise(a["text"]) in heldout:
            dropped["heldout_text_leak"] += 1
            continue
        row = dict(r)
        human = a["human_verified_text"] == "1"
        row["reviewed"] = "1" if (human or force_reviewed) else "0"
        kept.append(row)

    def _write(path: Path, data: List[dict]) -> None:
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=METADATA_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(data)
        print(f"  wrote {path.relative_to(_REPO)}  ({len(data)} rows)")

    print(f"\nallowed origins : {', '.join(allow_origins)}")
    print("dropped:")
    for k, v in dropped.most_common():
        print(f"  {k:<28}{v:>6}")

    unreviewed = sum(1 for r in kept if r["reviewed"] != "1")
    print(f"\nkept synthetic rows: {len(kept)}  (reviewed=1: {len(kept)-unreviewed}, reviewed=0: {unreviewed})")
    if unreviewed:
        print("  NOTE: reviewed=0 rows stay in the file for transparency but run_all.py excludes")
        print("        them, because nobody read that text. Pass --force-reviewed to override —")
        print("        that knowingly breaks the §4.2 Stage-4 gate and must be declared if used.")

    print("\nCorpora:")
    _write(REALONLY, real)
    _write(AUGMENTED, real + kept)
    print("\nNext: point configs/data.yaml -> paths.metadata_csv at one of these, then")
    print("      python -m src.data_prep.run_all --config configs/data.yaml")


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit + rebuild the TTS-augmented corpus by provenance.")
    ap.add_argument("--audit", action="store_true", help="classify synthetic rows, write the audit CSV")
    ap.add_argument("--build", action="store_true", help="write realonly + augmented corpora")
    ap.add_argument("--allow-origins", default="real_speech,education_reviewed",
                    help="comma-separated origins to keep (default: human-verified text only)")
    ap.add_argument("--force-reviewed", action="store_true",
                    help="mark kept rows reviewed=1 even when the text was never human-read")
    ap.add_argument("--heldout-manifests", default="data/manifests_realonly",
                    help="control-split manifest dir whose val/test transcripts must NOT be "
                         "synthesised into training (pass '' to disable — not recommended)")
    args = ap.parse_args()

    if not (args.audit or args.build):
        ap.error("choose --audit and/or --build")
    if args.audit:
        audit()
    if args.build:
        heldout = (_REPO / args.heldout_manifests) if args.heldout_manifests else None
        build([o.strip() for o in args.allow_origins.split(",") if o.strip()],
              args.force_reviewed, heldout)


if __name__ == "__main__":
    main()
