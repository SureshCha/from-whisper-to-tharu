"""Stage 1 — acquisition & format normalisation (§4.2.1).

Decode any input container and resample to 16 kHz mono PCM WAV via ffmpeg, the format Whisper
and MMS expect. ffmpeg must be on PATH.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def normalise_audio(src: str | Path, dst: str | Path, sample_rate: int = 16000, channels: int = 1) -> Path:
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH — required for Stage 1 format normalisation")
    cmd = [
        "ffmpeg", "-y", "-i", str(src),
        "-ac", str(channels),
        "-ar", str(sample_rate),
        "-sample_fmt", "s16",
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return dst
