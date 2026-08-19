"""Stage 2 — loudness normalisation + noise reduction (§4.2.2).

EBU R128 integrated-loudness normalisation (pyloudnorm) followed by spectral-gating noise
reduction (noisereduce). Heavy libs imported lazily.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional


def loudness_normalise(audio, sr: int, target_lufs: float = -23.0):
    import numpy as np  # type: ignore
    import pyloudnorm as pyln  # type: ignore

    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(audio)
    if not np.isfinite(loudness):
        return audio
    return pyln.normalize.loudness(audio, loudness, target_lufs)


def reduce_noise(audio, sr: int, stationary: bool = False, prop_decrease: float = 0.85):
    import noisereduce as nr  # type: ignore

    return nr.reduce_noise(y=audio, sr=sr, stationary=stationary, prop_decrease=prop_decrease)


def clean_file(
    src: str | Path,
    dst: str | Path,
    target_lufs: float = -23.0,
    noise_reduction: bool = True,
    stationary: bool = False,
    prop_decrease: float = 0.85,
) -> Path:
    import librosa  # type: ignore
    import soundfile as sf  # type: ignore

    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    audio, sr = librosa.load(str(src), sr=None, mono=True)
    audio = loudness_normalise(audio, sr, target_lufs)
    if noise_reduction:
        audio = reduce_noise(audio, sr, stationary, prop_decrease)
    sf.write(str(dst), audio, sr)
    return dst
