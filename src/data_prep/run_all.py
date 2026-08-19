"""Orchestrate the five data-prep stages (§4.2) and emit train/val/test manifests.

Input:  data/metadata.csv  (one row per *reviewed* utterance — see data/README.md)
Output: data/manifests/{train,val,test}.jsonl  +  a corpus summary printed to stdout.

The heavy per-file audio work (Stages 1-4) runs only when ``--process-audio`` is passed and the
audio libraries are installed; by default this builds manifests from an already-prepared
metadata.csv and performs the speaker-independent split (Stage 5), which is the step the thesis
results depend on most.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Dict, List

from ..common.config import load_config
from ..common.manifest import Utterance, write_manifest
from ..common.partition import partition_speaker_independent


def _detect_unsliced_audio(rows: List[Utterance]) -> Dict[str, List[str]]:
    """Flag rows that share an audio_path with any other row.

    The loader (librosa.load(u.audio_path, ...)) has no start/end offset to work with — it reads
    the WHOLE file named by audio_path. So audio_path must be one-to-one with a row: if two rows
    share a path, at most one of them can possibly be loading the audio it actually refers to, and
    there is no way to tell which (if either) is correct. This is the signature of a row still
    pointing at a shared multi-utterance source recording instead of its own cut segment (see
    data_acquisition/cut_segments.py).
    """
    from collections import defaultdict

    by_path: Dict[str, List[Utterance]] = defaultdict(list)
    for u in rows:
        by_path[u.audio_path].append(u)

    return {
        path: [u.utterance_id for u in group]
        for path, group in by_path.items()
        if len(group) > 1
    }


def load_metadata(csv_path: str | Path) -> List[Utterance]:
    rows: List[Utterance] = []
    with Path(csv_path).open("r", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            reviewed = str(r.get("reviewed", "1")).strip() in {"1", "true", "True", "yes"}
            if not reviewed:
                continue  # §4.2 Stage 4: only human-verified rows enter train/test
            rows.append(
                Utterance(
                    utterance_id=r["utterance_id"],
                    audio_path=Path(r["audio_path"]).as_posix(),  # normalise Windows backslashes → forward slashes
                    text=r["text"],
                    speaker_id=r["speaker_id"],
                    dialect=r["dialect"].strip().lower(),
                    source_type=r["source_type"].strip().lower(),
                    duration_s=float(r.get("duration_s", 0) or 0),
                    nepali_text=(r.get("nepali_text") or None),
                    reviewed=True,
                    start_s=(float(r["start_s"]) if r.get("start_s") else None),
                    end_s=(float(r["end_s"]) if r.get("end_s") else None),
                )
            )

    suspect = _detect_unsliced_audio(rows)
    if suspect:
        bad_ids = {uid for ids in suspect.values() for uid in ids}
        print(f"WARNING: {len(bad_ids)} row(s) across {len(suspect)} file(s) look like they still "
              f"point at a shared multi-utterance recording rather than their own cut segment:")
        for path, ids in suspect.items():
            print(f"  {path}  ({len(ids)} rows, e.g. {ids[:3]})")
        print("These rows are EXCLUDED from this build to avoid training on misaligned audio. "
              "Fix with data_acquisition/cut_segments.py (needs the original segment timestamps) "
              "then re-run.")
        rows = [u for u in rows if u.utterance_id not in bad_ids]
    return rows


def summarise(records: List[Utterance]) -> str:
    hours = sum(u.duration_s for u in records) / 3600.0
    by_dialect = Counter(u.dialect for u in records)
    by_source = Counter(u.source_type for u in records)
    lines = [
        f"Utterances: {len(records)}",
        f"Total hours: {hours:.2f}",
        f"By dialect: {dict(by_dialect)}",
        f"By source:  {dict(by_source)}",
        f"Speakers:   {len({u.speaker_id for u in records})}",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build speaker-independent corpus manifests (§4.2).")
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--process-audio", action="store_true",
                    help="run Stages 1-4 per file (requires audio libs + ffmpeg)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    meta_csv = cfg["paths"]["metadata_csv"]
    manifest_dir = Path(cfg["paths"]["manifest_dir"])

    if args.process_audio:
        # Stages 1-4 are file-level transforms; wired here for the real corpus build.
        from .pipeline_audio import process_corpus  # local import keeps audio libs optional

        process_corpus(cfg)

    records = load_metadata(meta_csv)
    if not records:
        raise SystemExit(f"No reviewed rows found in {meta_csv}. Nothing to partition.")

    split_cfg = cfg["split"]
    train, val, test = partition_speaker_independent(
        records,
        test_frac=split_cfg["test_frac"],
        val_frac=split_cfg["val_frac"],
        stratify_by=split_cfg.get("stratify_by", "dialect"),
        seed=cfg.get("seed", 42),
    )

    write_manifest(train, manifest_dir / "train.jsonl")
    write_manifest(val, manifest_dir / "val.jsonl")
    write_manifest(test, manifest_dir / "test.jsonl")

    print("=== Corpus summary ===")
    print(summarise(records))
    print(f"\nSplit (utterances): train={len(train)} val={len(val)} test={len(test)}")
    print(f"Manifests written to {manifest_dir}/")


if __name__ == "__main__":
    main()
