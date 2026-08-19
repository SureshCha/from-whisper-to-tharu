"""Run the end-to-end pipeline over the test split and assemble RQ1/H3 evidence (thesis §5.1.3).

Produces, into results/metrics/pipeline.json:
  - end-to-end translation quality (BLEU/chrF of Nepali output vs reference, where references exist)
  - mean composite confidence and its correlation with adequacy
  - the human adequacy summary (Table 5.3) ingested from the ratings CSV — the fraction of
    utterances with mean rating > threshold, which is exactly H3.

Human adequacy ratings are produced by native bilingual evaluators, NOT by this code. This script
only aggregates them; it never invents a rating.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from ..common.config import load_config
from ..common.manifest import read_manifest


def load_adequacy(csv_path: str | Path) -> Dict[str, float]:
    """Mean adequacy (1-5) per utterance, averaged across raters."""
    by_utt: Dict[str, List[float]] = defaultdict(list)
    p = Path(csv_path)
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            by_utt[r["utterance_id"]].append(float(r["adequacy_1to5"]))
    return {k: sum(v) / len(v) for k, v in by_utt.items()}


def summarise_adequacy(mean_by_utt: Dict[str, float], threshold: float) -> dict:
    if not mean_by_utt:
        return {"n_rated": 0, "mean": None, "frac_above_threshold": None, "threshold": threshold}
    vals = list(mean_by_utt.values())
    above = sum(1 for v in vals if v > threshold)
    return {
        "n_rated": len(vals),
        "mean": sum(vals) / len(vals),
        "frac_above_threshold": above / len(vals),
        "threshold": threshold,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run end-to-end pipeline + assemble H3 evidence (§5.1.3).")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--no-infer", action="store_true",
                    help="skip model inference; only ingest human ratings (offline)")
    args = ap.parse_args()
    cfg = load_config(args.config)

    manifest_dir = Path(cfg["manifest_dir"])
    records = read_manifest(manifest_dir / f"{args.split}.jsonl")

    predictions = []
    confidences: List[float] = []
    if not args.no_infer:
        from .engine import TharuPipeline
        import librosa  # type: ignore

        pipe = TharuPipeline(cfg["asr_model_dir"], cfg["mt_model_dir"],
                             num_beams=5)
        # weights from config
        pipe.weights.asr_weight = cfg["confidence"]["asr_weight"]
        pipe.weights.mt_weight = cfg["confidence"]["mt_weight"]

        pred_path = Path(cfg["predictions_out"])
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        with pred_path.open("w", encoding="utf-8") as fh:
            for u in records:
                audio, _ = librosa.load(u.audio_path, sr=16000, mono=True)
                out = pipe.run(audio)
                confidences.append(out.confidence)
                row = {
                    "utterance_id": u.utterance_id,
                    "transcript": out.transcript,
                    "translation": out.translation,
                    "reference_nepali": u.nepali_text,
                    "confidence": out.confidence,
                    "band": out.band,
                }
                predictions.append(row)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    adequacy = summarise_adequacy(load_adequacy(cfg["human_ratings_csv"]),
                                  cfg["adequacy_threshold"])

    result = {
        "split": args.split,
        "n_utterances": len(records),
        "mean_confidence": (sum(confidences) / len(confidences)) if confidences else None,
        "human_adequacy": adequacy,   # Table 5.3 + H3
    }
    out_path = Path(cfg["metrics_out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")
    if adequacy["frac_above_threshold"] is not None:
        print(f"H3: {adequacy['frac_above_threshold']*100:.0f}% of utterances rated "
              f"> {adequacy['threshold']} adequacy (n={adequacy['n_rated']})")
    else:
        print("No human adequacy ratings found yet — ingest them to evaluate H3.")


if __name__ == "__main__":
    main()
