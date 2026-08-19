"""Stage 3 — voice activity detection & segmentation (§4.2.3).

Split long recordings into speech segments no longer than Whisper's 30 s window using Silero VAD.
Returns a list of (start_s, end_s) tuples; the orchestrator writes one segment WAV per tuple.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple


def segment_speech(
    audio_path: str | Path,
    min_speech_ms: int = 500,
    min_silence_ms: int = 300,
    max_segment_s: float = 30.0,
    speech_pad_ms: int = 100,
    sample_rate: int = 16000,
) -> List[Tuple[float, float]]:
    import torch  # type: ignore

    model, utils = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)
    (get_speech_timestamps, _, read_audio, *_rest) = utils
    wav = read_audio(str(audio_path), sampling_rate=sample_rate)
    ts = get_speech_timestamps(
        wav,
        model,
        sampling_rate=sample_rate,
        min_speech_duration_ms=min_speech_ms,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=speech_pad_ms,
    )
    segments: List[Tuple[float, float]] = []
    for seg in ts:
        start, end = seg["start"] / sample_rate, seg["end"] / sample_rate
        # split anything longer than the Whisper window
        while end - start > max_segment_s:
            segments.append((start, start + max_segment_s))
            start += max_segment_s
        segments.append((start, end))
    return segments
