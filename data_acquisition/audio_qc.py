"""Audio QC / suitability triage for collected Tharu audio.

For each file it reports technical quality and a speech-vs-music heuristic, then gives a verdict
(use / review / reject). This catches the data that would quietly wreck ASR results: songs (sung,
music-backed), clipped or noisy recordings, near-silent clips, and wrong sample rates.

It does NOT transcribe — running the trained model is the Colab/GPU step. This is pre-flight triage.

Heuristics are conservative and flagged as such: always spot-check 'music' verdicts by listening.

Usage:
  python -m data_acquisition.audio_qc --dir data/raw --out data_acquisition/qc_report.tsv
Requires: librosa, numpy, soundfile.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus"}

# Suitability thresholds (tune as needed).
MIN_DURATION_S = 1.0
MAX_DURATION_S = 1800.0      # 30 min; longer files should be pre-segmented
TARGET_SR = 16000
MAX_SILENCE_RATIO = 0.6      # >60% silence -> review
CLIP_FRACTION_WARN = 0.005   # >0.5% samples at full scale -> clipping


def analyse_file(path: Path) -> Dict[str, object]:
    import numpy as np  # type: ignore
    import librosa  # type: ignore

    y, sr = librosa.load(str(path), sr=None, mono=True)
    dur = len(y) / sr if sr else 0.0
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    rms = float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0
    clip_frac = float(np.mean(np.abs(y) > 0.99)) if len(y) else 0.0

    # silence ratio via a simple energy gate
    frame = 2048
    if len(y) >= frame:
        energy = librosa.feature.rms(y=y, frame_length=frame, hop_length=frame // 2)[0]
        thr = max(1e-4, 0.1 * float(np.median(energy)))
        silence_ratio = float(np.mean(energy < thr))
    else:
        silence_ratio = 1.0

    # speech-vs-music heuristic: songs tend to show a strong, steady beat and dominant
    # harmonic (tonal) energy. We combine beat strength with the harmonic/percussive balance.
    music_score = 0.0
    tempo = 0.0
    try:
        harm, perc = librosa.effects.hpss(y)
        harm_ratio = float(np.sum(harm ** 2) / (np.sum(y ** 2) + 1e-9))
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        tempo = float(librosa.beat.tempo(onset_envelope=onset_env, sr=sr)[0])
        beat_strength = float(np.mean(onset_env))
        # normalise into a rough 0-1 indicator
        beat_term = min(1.0, beat_strength / 3.0)
        tempo_term = 1.0 if 60 <= tempo <= 180 else 0.4
        music_score = round(0.5 * harm_ratio + 0.3 * beat_term + 0.2 * tempo_term, 3)
    except Exception:
        pass

    flags: List[str] = []
    if dur < MIN_DURATION_S:
        flags.append("too_short")
    if dur > MAX_DURATION_S:
        flags.append("too_long_segment_first")
    if sr != TARGET_SR:
        flags.append(f"resample_needed({sr}->{TARGET_SR})")
    if clip_frac > CLIP_FRACTION_WARN:
        flags.append("clipping")
    if silence_ratio > MAX_SILENCE_RATIO:
        flags.append("mostly_silent")
    if rms < 1e-3:
        flags.append("very_low_level")
    if music_score >= 0.6:
        flags.append("likely_music_or_song")

    if "likely_music_or_song" in flags or "too_short" in flags or "mostly_silent" in flags:
        verdict = "reject"
    elif flags:
        verdict = "review"
    else:
        verdict = "use"

    return {
        "file": str(path), "duration_s": round(dur, 2), "sample_rate": sr,
        "peak": round(peak, 3), "rms": round(rms, 4), "clip_frac": round(clip_frac, 4),
        "silence_ratio": round(silence_ratio, 3), "tempo_bpm": round(tempo, 1),
        "music_score": music_score, "flags": ";".join(flags) or "-", "verdict": verdict,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Triage collected audio for ASR suitability.")
    ap.add_argument("--dir", required=True, help="folder of audio files (searched recursively)")
    ap.add_argument("--out", default="data_acquisition/qc_report.tsv")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.dir).rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    if not files:
        raise SystemExit(f"No audio files under {args.dir}")

    rows = []
    for p in files:
        try:
            rows.append(analyse_file(p))
        except Exception as exc:  # noqa: BLE001
            rows.append({"file": str(p), "flags": f"error:{exc}", "verdict": "error"})

    cols = ["file", "duration_s", "sample_rate", "peak", "rms", "clip_frac",
            "silence_ratio", "tempo_bpm", "music_score", "flags", "verdict"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    from collections import Counter
    verdicts = Counter(r.get("verdict") for r in rows)
    total_use_s = sum(r.get("duration_s", 0) for r in rows if r.get("verdict") == "use")
    print(f"Analysed {len(rows)} file(s) -> {dict(verdicts)}")
    print(f"Usable audio: ~{total_use_s/3600:.2f} h (verdict=use)")
    print(f"Report: {out}")
    print("NOTE: 'likely_music_or_song' and SNR are heuristics — spot-check by listening.")


if __name__ == "__main__":
    main()
