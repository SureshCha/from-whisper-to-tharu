"""Auto-fill DRAFT transcripts into a segment worksheet using Whisper-medium (thesis §4.2 Stage 4).

Reads a worksheet CSV (utterance_id, source_file, start_s, end_s, ... , text, reviewed), slices each
segment out of the source audio, runs zero-shot Whisper-medium, and writes the draft into the `text`
column with `reviewed=0` and a `draft_model` provenance tag. The ORIGINAL worksheet is preserved; a
new `*_drafts.csv` is written.

IMPORTANT — these are DRAFTS, not ground truth. Tharu is not in Whisper's languages, so the drafts
will be rough and must be corrected by a Tharu-speaking reviewer (who sets reviewed=1) before any row
enters training or test. Tagging the source with a related Devanagari language (--language ne) often
yields a more correctable Devanagari draft than auto-detect.

[GPU] Intended for Colab / a CUDA machine. Requires torch, transformers, librosa, soundfile.

Usage (Colab):
  python -m src.data_prep.transcribe_worksheet \
      --worksheet "udaypur_program_segments.csv" \
      --audio "ytmp3free.cc_..._udaypur...mp3" \
      --language ne
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List


def load_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    ap = argparse.ArgumentParser(description="Fill DRAFT transcripts into a worksheet (Whisper-medium).")
    ap.add_argument("--worksheet", required=True, help="segment worksheet CSV")
    ap.add_argument("--audio", help="source audio file (defaults to source_file column, resolved next to the worksheet)")
    ap.add_argument("--model", default="openai/whisper-medium")
    ap.add_argument("--language", default=None,
                    help="optional language code to tag the audio, e.g. 'ne' (Nepali) for Devanagari drafts")
    ap.add_argument("--out", default=None, help="output CSV (default: <worksheet>_drafts.csv)")
    ap.add_argument("--overwrite-text", action="store_true",
                    help="also overwrite rows that already have text (default: only fill empty ones)")
    ap.add_argument("--flag-oov", action="store_true",
                    help="also add out-of-dictionary flags (oov_count, oov_rate, text_flagged)")
    ap.add_argument("--lexicon", default="data_acquisition/dictionary/out/lexicon.tsv",
                    help="lexicon TSV used for --flag-oov")
    args = ap.parse_args()

    ws = Path(args.worksheet)
    rows = load_rows(ws)
    if not rows:
        raise SystemExit(f"No rows in {ws}")

    import torch  # type: ignore
    import librosa  # type: ignore
    from transformers import pipeline as hf_pipeline  # type: ignore

    device = 0 if torch.cuda.is_available() else -1
    asr = hf_pipeline("automatic-speech-recognition", model=args.model, device=device)
    gen_kwargs = {"language": args.language} if args.language else {}

    # cache audio per source file (resampled to 16 kHz mono once)
    audio_cache: Dict[str, "tuple"] = {}

    def get_audio(name: str):
        if name not in audio_cache:
            path = args.audio or str(ws.parent / name)
            y, sr = librosa.load(path, sr=16000, mono=True)
            audio_cache[name] = (y, sr)
        return audio_cache[name]

    n_done = 0
    for r in rows:
        if r.get("text", "").strip() and not args.overwrite_text:
            continue
        try:
            y, sr = get_audio(r["source_file"])
            s, e = float(r["start_s"]), float(r["end_s"])
            clip = y[int(s * sr): int(e * sr)]
            if clip.size == 0:
                continue
            draft = asr(clip, generate_kwargs=gen_kwargs)["text"].strip() if gen_kwargs \
                else asr(clip)["text"].strip()
            r["text"] = draft
            r["reviewed"] = "0"
            r["draft_model"] = args.model + (f"|lang={args.language}" if args.language else "")
            n_done += 1
        except Exception as exc:  # noqa: BLE001
            r["draft_model"] = f"ERROR: {exc}"

    if args.flag_oov:
        try:
            from data_acquisition.dictionary.oov import load_known_vocab, flag_oov
            known = load_known_vocab(args.lexicon)
            for r in rows:
                oov, annotated, rate = flag_oov(r.get("text", ""), known)
                r["oov_count"], r["oov_rate"], r["text_flagged"] = len(oov), rate, annotated
            print(f"Flagged out-of-dictionary words against {len(known)} known forms.")
        except Exception as exc:  # noqa: BLE001
            print(f"(OOV flagging skipped: {exc})")

    out = Path(args.out) if args.out else ws.with_name(ws.stem + "_drafts.csv")
    fieldnames = list(rows[0].keys())
    for c in ("draft_model", "oov_count", "oov_rate", "text_flagged"):
        if c not in fieldnames and any(c in r for r in rows):
            fieldnames.append(c)
    with out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"Drafted {n_done} segment(s) -> {out}")
    print("NEXT: a Tharu speaker corrects each `text`, fixes spelling against the NFDIN dictionary,")
    print("and sets reviewed=1. Only reviewed rows enter training/test.")


if __name__ == "__main__":
    main()
