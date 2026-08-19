"""Build the per-evaluator adequacy rating sheets for H3 (Appendix C).

One sheet per rater, containing the held-out test utterances in a fixed randomised order (seed 42,
identical across raters so both see the same sequence). `nepali_output` is filled from the pipeline
predictions when they exist, and left blank otherwise so the sheets can be prepared and circulated
before the GPU run finishes.

Deliberately withheld from the sheets (Appendix C §C.3): the composite confidence score, the model
arm, the automatic metrics, and the other rater's ratings. Confidence is withheld because §5.1.3
reports the confidence/adequacy correlation, which would be circular if raters could see it.

Usage:
  python -m data_acquisition.make_rating_sheets --raters suresh_c gyani_maya_t
  python -m data_acquisition.make_rating_sheets --raters suresh_c gyani_maya_t \
      --predictions results/predictions/pipeline_test.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SEED = 42
FIELDS = ["utterance_id", "tharu_reference", "nepali_output", "adequacy_1to5", "note"]


def load_manifest(path: Path) -> List[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_predictions(path: Path) -> Dict[str, str]:
    if not path or not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["utterance_id"]] = (r.get("translation") or "").strip()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build H3 adequacy rating sheets (Appendix C).")
    ap.add_argument("--manifest", default="data/manifests_realonly/test.jsonl")
    ap.add_argument("--predictions", default="results/predictions/pipeline_test.jsonl")
    ap.add_argument("--raters", nargs="+", required=True, help="rater ids, e.g. suresh_c gyani_maya_t")
    ap.add_argument("--out-dir", default="data/human_eval")
    args = ap.parse_args()

    records = load_manifest(Path(args.manifest))
    preds = load_predictions(Path(args.predictions))

    # One fixed order, shared by every rater (Appendix C §C.5 step 2).
    order = list(records)
    random.Random(SEED).shuffle(order)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for rater in args.raters:
        path = out_dir / f"adequacy_{rater}.csv"
        if path.exists():
            print(f"  SKIP {path.name} — already exists (not overwriting a partly-filled sheet)")
            continue
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            for u in order:
                w.writerow({
                    "utterance_id": u["utterance_id"],
                    "tharu_reference": u["text"],
                    "nepali_output": preds.get(u["utterance_id"], ""),
                    "adequacy_1to5": "",
                    "note": "",
                })
        print(f"  wrote {path}  ({len(order)} utterances)")

    filled = sum(1 for u in order if preds.get(u["utterance_id"]))
    print(f"\nutterances: {len(order)} | nepali_output pre-filled: {filled}")
    if not filled:
        print("Pipeline predictions not found — sheets are ready but `nepali_output` is empty.")
        print("Re-run this after `src.pipeline.run_pipeline` to populate it (existing sheets are")
        print("never overwritten, so delete them first if you want them regenerated).")
    print("\nWhen both sheets are complete, merge them:")
    print("  python -m data_acquisition.make_rating_sheets --merge")


def merge(out_dir: Path) -> None:
    rows = []
    for p in sorted(out_dir.glob("adequacy_*.csv")):
        if p.name == "adequacy_ratings.csv":
            continue
        rater = p.stem.replace("adequacy_", "")
        with p.open(encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                v = (r.get("adequacy_1to5") or "").strip()
                if v:
                    rows.append({"utterance_id": r["utterance_id"], "rater_id": rater,
                                 "adequacy_1to5": v})
    dst = out_dir / "adequacy_ratings.csv"
    with dst.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["utterance_id", "rater_id", "adequacy_1to5"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {dst} ({len(rows)} ratings from "
          f"{len({r['rater_id'] for r in rows})} rater(s))")


if __name__ == "__main__":
    if "--merge" in sys.argv:
        merge(Path("data/human_eval"))
    else:
        main()
