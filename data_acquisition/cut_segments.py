"""Cut real per-utterance audio files from a timestamped worksheet, and repair metadata.csv rows
that currently point at a shared multi-utterance source file instead of their own clip.

Why this exists: if metadata.csv stores only `duration_s` for a row whose `audio_path` is a long
source recording shared by many other rows, there is no way to recover WHICH part of that recording
the row refers to — training would load the wrong audio for every such row. This script joins the
original timestamped worksheet (utterance_id, source_file, start_s, end_s — produced by
audio_qc/transcribe_worksheet) back onto metadata.csv, physically cuts each segment into its own
16 kHz mono WAV (via soundfile + scipy, no ffmpeg required), and rewrites `audio_path` (plus adds
`start_s`/`end_s` columns) only for the rows it could match. Unmatched rows are left untouched and
reported, so they can be fixed deliberately rather than silently mis-trained on.

Usage:
  python -m data_acquisition.cut_segments \
      --worksheet ../audio/udaypur_program_segments.csv \
      --source-audio ../audio/ytmp3free.cc_..._udaypur....mp3 \
      --metadata data/metadata.csv \
      --out-dir data/processed/segments
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

TARGET_SR = 16000


def _resample(y, orig_sr: int, target_sr: int):
    if orig_sr == target_sr:
        return y
    import numpy as np
    from scipy.signal import resample_poly

    from math import gcd
    g = gcd(orig_sr, target_sr)
    up, down = target_sr // g, orig_sr // g
    return resample_poly(y, up, down).astype(np.float32)


def load_source_audio(path: str | Path, target_sr: int = TARGET_SR):
    """Load any source recording as (mono float32 array, sample_rate).

    soundfile handles WAV/FLAC/OGG but NOT compressed video containers — an .mp4 raises
    "Format not recognised". Since sources are often downloaded as .mp4/.m4a, fall back to decoding
    via ffmpeg into a temporary mono WAV at target_sr. One ffmpeg call per source file; slicing then
    happens in memory as before.
    """
    import soundfile as sf  # type: ignore

    path = Path(path)
    try:
        y, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if getattr(y, "ndim", 1) > 1:
            y = y.mean(axis=1)
        return y, sr
    except Exception as exc:  # noqa: BLE001 — any decode failure falls through to ffmpeg
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(
                f"Cannot decode {path.name} with soundfile ({exc}), and ffmpeg is not on PATH.\n"
                "Install ffmpeg, or pre-convert the source to WAV."
            ) from exc

    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tmp_wav = Path(td) / "decoded.wav"
        cmd = [
            "ffmpeg", "-y", "-v", "error", "-i", str(path),
            "-ac", "1", "-ar", str(target_sr), "-sample_fmt", "s16",
            str(tmp_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0 or not tmp_wav.exists():
            raise RuntimeError(
                f"ffmpeg failed to decode {path.name}: "
                f"{proc.stderr.decode(errors='replace')[-300:]}"
            )
        y, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=False)
        if getattr(y, "ndim", 1) > 1:
            y = y.mean(axis=1)
        return y, sr


def load_worksheet(path: Path) -> Dict[str, Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig") as fh:
        return {r["utterance_id"]: r for r in csv.DictReader(fh)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Cut per-utterance audio from a timestamped worksheet.")
    ap.add_argument("--worksheet", required=True, help="CSV with utterance_id, start_s, end_s")
    ap.add_argument("--source-audio", required=True, help="the shared source recording to slice")
    ap.add_argument("--metadata", default="data/metadata.realonly.csv")
    ap.add_argument("--out-dir", default="data/processed/segments")
    ap.add_argument("--pad-s", type=float, default=0.05, help="small padding added each side of a cut")
    args = ap.parse_args()

    import soundfile as sf  # type: ignore
    import numpy as np

    ws = load_worksheet(Path(args.worksheet))
    meta_path = Path(args.metadata)
    with meta_path.open("r", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"No rows in {meta_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading source audio {args.source_audio} ...")
    y, sr = load_source_audio(args.source_audio)   # handles .mp4/.m4a via ffmpeg fallback
    total_s = len(y) / sr
    print(f"  {total_s/60:.1f} min at {sr} Hz")

    matched, unmatched = 0, []
    fieldnames = list(rows[0].keys())
    for c in ("start_s", "end_s"):
        if c not in fieldnames:
            fieldnames.append(c)

    for r in rows:
        uid = r["utterance_id"]
        if uid not in ws:
            if r["audio_path"] == Path(args.source_audio).name:
                unmatched.append(uid)
            continue
        w = ws[uid]
        s = max(0.0, float(w["start_s"]) - args.pad_s)
        e = min(total_s, float(w["end_s"]) + args.pad_s)
        clip = y[int(s * sr): int(e * sr)]
        if clip.size == 0:
            unmatched.append(uid)
            continue
        clip16k = _resample(clip, sr, TARGET_SR)
        dest = out_dir / f"{uid}.wav"
        sf.write(str(dest), clip16k, TARGET_SR, subtype="PCM_16")
        r["audio_path"] = str(dest.as_posix())
        r["start_s"], r["end_s"] = round(s, 3), round(e, 3)
        r["duration_s"] = round(e - s, 3)
        matched += 1

    backup = meta_path.with_suffix(".pre-cut.csv")
    shutil.copy(meta_path, backup)
    with meta_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"\nCut {matched} segment(s) into {out_dir}/ and updated {meta_path}")
    print(f"(previous metadata preserved at {backup})")
    if unmatched:
        print(f"\n{len(unmatched)} row(s) referencing this source file could NOT be matched to a "
              f"timestamp and were left UNCHANGED (still pointing at the full source file):")
        for uid in unmatched[:20]:
            print(f"  - {uid}")
        print("These rows are not safe to train on until real timestamps are found or they are "
              "re-segmented. They are not deleted, only left as-is for you to decide.")


if __name__ == "__main__":
    main()
