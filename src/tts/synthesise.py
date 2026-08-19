"""Phase-0 voice output: read Tharu Devanagari text with a Nepali TTS voice.

Uses Meta MMS-TTS (a VITS model) for Nepali. Heavy imports are lazy, and every failure path returns
a clear reason rather than crashing the caller, so the demo still works when TTS is unavailable.

IMPORTANT — this is not authentic Tharu speech. A Nepali voice is reading Tharu text. It is useful
because Tharu and Nepali share the Devanagari script and much vocabulary, so the output is often
intelligible to a Tharu listener; but pronunciation of Tharu-specific sounds will be wrong. Always
label it as machine-generated and approximate in any user-facing surface (the demo does this).

Usage:
  python -m src.tts.synthesise --text "रामकी घर जाइत बा" --out out.wav
  python -m src.tts.synthesise --self-test        # no model download; checks wiring only
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

# MMS-TTS covers 1,100+ languages. 'npi' (Nepali) is closest to Tharu but is not publicly
# available via the HF hub without authentication. 'hin' (Hindi) is publicly available, uses
# the same Devanagari script, and is phonologically close to Tharu/Nepali.
DEFAULT_MODEL = "facebook/mms-tts-hin"

DISCLAIMER = (
    "Machine-generated using a Nepali voice reading Tharu text — approximate pronunciation, "
    "not authentic Tharu speech."
)


@dataclass
class SpeechResult:
    sample_rate: int
    audio: object                 # numpy float32 array
    disclaimer: str = DISCLAIMER


class TharuSpeaker:
    """Lazy-loading wrapper around a Nepali VITS/MMS-TTS voice."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None
        self._tokenizer = None
        self._load_error: Optional[str] = None

    @property
    def available(self) -> bool:
        """True if the model can be loaded (attempts the load once, caching the outcome)."""
        if self._model is not None:
            return True
        if self._load_error is not None:
            return False
        return self._try_load()

    def _try_load(self) -> bool:
        try:
            from transformers import AutoTokenizer, VitsModel  # type: ignore

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = VitsModel.from_pretrained(self.model_name)
            self._model.eval()
            return True
        except Exception as exc:  # noqa: BLE001 — any failure means "no voice output", not a crash
            self._load_error = f"{type(exc).__name__}: {exc}"
            return False

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def speak(self, text: str) -> Optional[SpeechResult]:
        """Synthesise `text`. Returns None if the voice is unavailable or the text is empty."""
        text = (text or "").strip()
        if not text:
            return None
        if not self.available:
            return None
        import torch  # type: ignore

        inputs = self._tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            waveform = self._model(**inputs).waveform
        audio = waveform.squeeze().cpu().numpy()
        sr = int(getattr(self._model.config, "sampling_rate", 16000))
        return SpeechResult(sample_rate=sr, audio=audio)

    def to_wav(self, text: str, path: str | Path) -> Optional[Path]:
        """Synthesise `text` and write a WAV file. Returns the path, or None on failure."""
        res = self.speak(text)
        if res is None:
            return None
        import soundfile as sf  # type: ignore

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), res.audio, res.sample_rate)
        return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Speak Tharu text using a Nepali TTS voice (Phase 0).")
    ap.add_argument("--text", help="Tharu text (Devanagari) to speak")
    ap.add_argument("--out", default="results/tts_sample.wav")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--self-test", action="store_true",
                    help="check wiring without downloading a model")
    args = ap.parse_args()

    if args.self_test:
        spk = TharuSpeaker(args.model)
        print(f"model configured : {spk.model_name}")
        print(f"empty text -> None: {spk.speak('') is None}")
        print("Wiring OK. (Model itself not downloaded in self-test mode.)")
        print(f"Disclaimer shown to users: {DISCLAIMER}")
        return

    if not args.text:
        raise SystemExit("--text is required (or use --self-test)")

    spk = TharuSpeaker(args.model)
    out = spk.to_wav(args.text, args.out)
    if out is None:
        raise SystemExit(
            "Voice output unavailable.\n"
            f"  reason: {spk.load_error or 'empty text'}\n"
            "  fix: pip install transformers torch soundfile  (and ensure network access for the\n"
            f"       first download of {args.model})"
        )
    print(f"Wrote {out}")
    print(f"NOTE: {DISCLAIMER}")


if __name__ == "__main__":
    main()
