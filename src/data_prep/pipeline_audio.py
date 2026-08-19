"""Wire Stages 1-4 over the raw corpus (§4.2.1-4.2.4).

Reads raw recordings listed in metadata.csv, runs format normalisation -> cleaning -> VAD
segmentation -> zero-shot transcription bootstrap, and writes a per-segment review CSV that
bilingual reviewers complete before the corrected rows are folded back into metadata.csv.

Kept in its own module so importing the rest of data_prep never requires the audio stack.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

from .stage1_normalise import normalise_audio
from .stage2_clean import clean_file
from .stage3_vad import segment_speech
from .stage4_bootstrap import bootstrap_transcripts


def _read_raw_index(metadata_csv: str | Path) -> List[Dict[str, str]]:
    with Path(metadata_csv).open("r", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def process_corpus(cfg: dict) -> Path:
    import soundfile as sf  # type: ignore

    paths = cfg["paths"]
    processed = Path(paths["processed_dir"])
    processed.mkdir(parents=True, exist_ok=True)
    sr = cfg["audio"]["target_sample_rate"]

    raw_rows = _read_raw_index(paths["metadata_csv"])
    segment_paths: List[str] = []

    for row in raw_rows:
        raw_path = row["audio_path"]
        stem = Path(raw_path).stem
        norm = normalise_audio(
            raw_path, processed / f"{stem}.16k.wav",
            sample_rate=sr, channels=cfg["audio"]["target_channels"],
        )
        cleaned = clean_file(
            norm, processed / f"{stem}.clean.wav",
            target_lufs=cfg["loudness"]["target_lufs"],
            noise_reduction=cfg["noise_reduction"]["enabled"],
            stationary=cfg["noise_reduction"]["stationary"],
            prop_decrease=cfg["noise_reduction"]["prop_decrease"],
        )
        segments = segment_speech(
            cleaned,
            min_speech_ms=cfg["vad"]["min_speech_ms"],
            min_silence_ms=cfg["vad"]["min_silence_ms"],
            max_segment_s=cfg["vad"]["max_segment_s"],
            speech_pad_ms=cfg["vad"]["speech_pad_ms"],
            sample_rate=sr,
        )
        import librosa  # type: ignore

        audio, _ = librosa.load(str(cleaned), sr=sr, mono=True)
        for i, (start, end) in enumerate(segments):
            seg_path = processed / f"{stem}.seg{i:03d}.wav"
            sf.write(str(seg_path), audio[int(start * sr):int(end * sr)], sr)
            segment_paths.append(str(seg_path))

    review_csv = bootstrap_transcripts(
        segment_paths,
        Path(paths["processed_dir"]) / "review_queue.csv",
        model_name=cfg["bootstrap"]["model"],
        language=cfg["bootstrap"].get("language"),
    )
    print(f"Stages 1-4 complete. Review queue: {review_csv}")
    print("Fill 'corrected_transcript' + set reviewed=1, then merge into metadata.csv.")
    return review_csv
