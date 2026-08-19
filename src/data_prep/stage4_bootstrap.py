"""Stage 4 — semi-automated transcription bootstrap (§4.2.4).

A zero-shot Whisper-medium pass produces a *draft* transcript for each segment. This draft is
NOT ground truth: it is handed to bilingual reviewers for correction, and only the corrected,
human-verified text is written back to the manifest (``reviewed=True``). This module therefore
emits a review CSV rather than a final transcript.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import List


def bootstrap_transcripts(
    segment_paths: List[str],
    review_csv_out: str | Path,
    model_name: str = "openai/whisper-medium",
    language: str | None = None,
) -> Path:
    import torch  # type: ignore
    from transformers import pipeline as hf_pipeline  # type: ignore

    device = 0 if torch.cuda.is_available() else -1
    asr = hf_pipeline("automatic-speech-recognition", model=model_name, device=device)

    review_csv_out = Path(review_csv_out)
    review_csv_out.parent.mkdir(parents=True, exist_ok=True)
    with review_csv_out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["audio_path", "draft_transcript", "corrected_transcript", "reviewed"])
        for path in segment_paths:
            kwargs = {"generate_kwargs": {"language": language}} if language else {}
            draft = asr(path, **kwargs)["text"].strip()
            # corrected_transcript left blank for the human reviewer; reviewed=0 until filled
            writer.writerow([path, draft, "", 0])
    return review_csv_out
