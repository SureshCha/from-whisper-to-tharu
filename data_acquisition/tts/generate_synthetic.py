"""Generate synthetic TTS audio from Tharu text and add to the training corpus.

Reads a text file (one Tharu sentence per line, Devanagari) or a single --text sentence,
synthesises each using the existing TharuSpeaker (facebook/mms-tts-npi Nepali voice),
saves WAVs to data/processed/segments/syn_<NNN>.wav, and appends rows to data/metadata.csv
with source_type=synthetic so they are included in training but excluded from evaluation.

Usage:
  # Batch from file produced by extract_tts_sentences.py
  python -m data_acquisition.tts.generate_synthetic \\
      --input data_acquisition/tts/tharu_sentences.txt

  # Quick single-sentence test
  python -m data_acquisition.tts.generate_synthetic --text "रामकी घर जाइत बा"

After running, rebuild manifests:
  python -m src.data_prep.run_all --config configs/data.yaml
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import sys
from pathlib import Path

# Fix Windows console encoding for Devanagari output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent

_SEGMENTS_DIR = _REPO / "data" / "processed" / "segments"
_METADATA_CSV = _REPO / "data" / "metadata.csv"

_METADATA_FIELDS = [
    "utterance_id", "audio_path", "text", "speaker_id", "dialect",
    "source_type", "duration_s", "nepali_text", "reviewed", "start_s", "end_s",
]


def _next_syn_id(metadata: Path) -> int:
    """Return next available syn_NNN integer (collision-safe)."""
    max_n = 0
    if metadata.exists():
        with metadata.open(encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                uid = row.get("utterance_id", "")
                m = re.match(r"^syn_(\d+)$", uid)
                if m:
                    max_n = max(max_n, int(m.group(1)))
    return max_n + 1


def _append_row(metadata: Path, row: dict) -> None:
    """Append one row to metadata.csv, writing the header if the file is new."""
    write_header = not metadata.exists() or metadata.stat().st_size == 0
    with metadata.open("a", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_METADATA_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def synthesise_sentence(
    text: str,
    uid: str,
    speaker,           # TharuSpeaker instance
    segments_dir: Path,
    metadata: Path,
) -> bool:
    """Synthesise one sentence, save WAV, append metadata row. Returns True on success."""
    import soundfile as sf  # type: ignore

    wav_path = segments_dir / f"{uid}.wav"
    result = speaker.to_wav(text, wav_path)
    if result is None or not wav_path.exists():
        print(f"  SKIP {uid}: TTS returned nothing for: {text[:60]}", file=sys.stderr)
        return False

    info = sf.info(str(wav_path))
    duration = round(info.duration, 3)

    # audio_path stored relative to repo root (matches manifest convention)
    rel_audio = wav_path.relative_to(_REPO).as_posix()

    _append_row(metadata, {
        "utterance_id": uid,
        "audio_path": rel_audio,
        "text": text,
        "speaker_id": "tts_mms_npi",
        "dialect": "unknown",
        "source_type": "synthetic",
        "duration_s": duration,
        "nepali_text": "",
        "reviewed": 1,
        "start_s": "",
        "end_s": "",
    })
    return True


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Synthesise Tharu text → WAV + metadata rows (§4.2 TTS augmentation)."
    )
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", help="Text file with one Tharu sentence per line.")
    group.add_argument("--text", help="Single Tharu sentence (for quick testing).")
    ap.add_argument(
        "--dialect", default="unknown",
        help="Dialect tag for all rows in this batch (default: unknown).",
    )
    ap.add_argument(
        "--dry-run", action="store_true",
        help="Print sentences without generating audio.",
    )
    args = ap.parse_args()

    # Collect sentences
    if args.text:
        sentences = [args.text.strip()]
    else:
        src = Path(args.input)
        if not src.exists():
            print(f"ERROR: {src} not found.", file=sys.stderr)
            sys.exit(1)
        sentences = [l.strip() for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]

    if not sentences:
        print("No sentences to process.")
        return

    print(f"Sentences to synthesise: {len(sentences)}")

    if args.dry_run:
        for i, s in enumerate(sentences, 1):
            print(f"  [{i:04d}] {s}")
        return

    # Load TharuSpeaker (lazy import — keeps script lightweight without torch installed)
    sys.path.insert(0, str(_REPO))
    try:
        from src.tts.synthesise import TharuSpeaker  # type: ignore
    except ImportError as exc:
        print(f"ERROR: Cannot import TharuSpeaker: {exc}", file=sys.stderr)
        print("Make sure transformers and torch are installed.", file=sys.stderr)
        sys.exit(1)

    speaker = TharuSpeaker()
    if not speaker.available:
        print(f"ERROR: TharuSpeaker unavailable: {speaker.load_error}", file=sys.stderr)
        sys.exit(1)

    _SEGMENTS_DIR.mkdir(parents=True, exist_ok=True)

    start_id = _next_syn_id(_METADATA_CSV)
    ok = 0
    skip = 0

    for i, text in enumerate(sentences):
        uid = f"syn_{start_id + i:04d}"
        print(f"  [{i+1:04d}/{len(sentences)}] {uid}: {text[:55]}", end="\r")
        if synthesise_sentence(text, uid, speaker, _SEGMENTS_DIR, _METADATA_CSV):
            ok += 1
        else:
            skip += 1

    print()
    print(f"\nDone. Synthesised: {ok}  Skipped: {skip}")
    print(f"IDs: syn_{start_id:04d} … syn_{start_id+ok-1:04d}")
    print(f"\nNext step: python -m src.data_prep.run_all --config configs/data.yaml")


if __name__ == "__main__":
    main()
