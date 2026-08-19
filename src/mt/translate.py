"""Translate Tharu text to Nepali or English using mBART-50 + dictionary lookup.

Works with the base mBART-50 model (zero-shot) or a fine-tuned checkpoint.
Also provides dictionary-based translation using the NFDIN lexicon as a fallback.

Reusable: use for quick translation tests, interactive exploration, and batch translation.

Usage:
  python -m src.mt.translate --text "अंगुली"
  python -m src.mt.translate --text "अंगुली" --direction tharu_to_english
  python -m src.mt.translate --interactive
  python -m src.mt.translate --model-dir checkpoints/mbart-tharu-nepali --text "घर"
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Dictionary-based translation (instant, no model)
# ---------------------------------------------------------------------------

def load_dictionary(lexicon_tsv: Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Load NFDIN lexicon into Tharu→Nepali and Tharu→English lookup dicts."""
    tharu_to_ne: Dict[str, str] = {}
    tharu_to_en: Dict[str, str] = {}

    if not lexicon_tsv.exists():
        return tharu_to_ne, tharu_to_en

    with lexicon_tsv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            hw = row.get("headword", "").strip()
            if not hw:
                continue
            ne = row.get("nepali_gloss", "").strip()
            en = row.get("english_gloss", "").strip()
            if ne and hw not in tharu_to_ne:
                tharu_to_ne[hw] = ne
            if en and hw not in tharu_to_en:
                tharu_to_en[hw] = en

    return tharu_to_ne, tharu_to_en


def dict_translate(text: str, lookup: Dict[str, str]) -> str:
    """Word-by-word dictionary translation. Unknown words kept as-is."""
    words = text.split()
    translated = []
    for w in words:
        clean = w.strip("।,. ")
        if clean in lookup:
            translated.append(lookup[clean])
        else:
            translated.append(w)
    return " ".join(translated)


# ---------------------------------------------------------------------------
# Model-based translation (mBART-50)
# ---------------------------------------------------------------------------

def model_translate(
    text: str,
    model_dir: str,
    src_lang: str = "ne_NP",
    tgt_lang: str = "ne_NP",
    num_beams: int = 5,
    max_length: int = 200,
) -> str:
    """Translate using mBART-50 (base or fine-tuned)."""
    import torch
    from transformers import MBart50TokenizerFast, MBartForConditionalGeneration

    tok = MBart50TokenizerFast.from_pretrained(model_dir)
    tok.src_lang = src_lang
    model = MBartForConditionalGeneration.from_pretrained(model_dir)

    if torch.cuda.is_available():
        model = model.cuda()

    forced_bos = tok.lang_code_to_id.get(tgt_lang)
    enc = tok(text, return_tensors="pt", truncation=True, max_length=max_length)
    if torch.cuda.is_available():
        enc = {k: v.cuda() for k, v in enc.items()}

    gen = model.generate(
        **enc,
        forced_bos_token_id=forced_bos,
        num_beams=num_beams,
        max_length=max_length,
    )
    return tok.batch_decode(gen, skip_special_tokens=True)[0].strip()


# ---------------------------------------------------------------------------
# Interactive REPL
# ---------------------------------------------------------------------------

def interactive_mode(
    model_dir: str,
    lexicon_tsv: Path,
    directions: List[str],
):
    """Interactive translation loop."""
    tharu_to_ne, tharu_to_en = load_dictionary(lexicon_tsv)

    lang_map = {
        "tharu_to_nepali": ("ne_NP", "ne_NP"),
        "tharu_to_english": ("ne_NP", "en_XX"),
    }

    print("\n=== Tharu Translator (interactive) ===")
    print(f"Model: {model_dir}")
    print(f"Dictionary: {len(tharu_to_ne)} Tharu→Nepali, {len(tharu_to_en)} Tharu→English")
    print("Type a Tharu sentence (Devanagari). Type 'quit' to exit.\n")

    while True:
        try:
            text = input("Tharu> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text or text.lower() in ("quit", "exit", "q"):
            break

        # Dictionary translation
        if "tharu_to_nepali" in directions:
            dict_ne = dict_translate(text, tharu_to_ne)
            print(f"  Dict→Nepali:  {dict_ne}")
        if "tharu_to_english" in directions:
            dict_en = dict_translate(text, tharu_to_en)
            print(f"  Dict→English: {dict_en}")

        # Model translation
        for direction in directions:
            src, tgt = lang_map[direction]
            try:
                result = model_translate(text, model_dir, src, tgt)
                label = "Nepali" if tgt == "ne_NP" else "English"
                print(f"  mBART→{label}: {result}")
            except Exception as exc:
                print(f"  mBART→{direction}: ERROR: {exc}")
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Translate Tharu text using mBART-50 + dictionary lookup."
    )
    ap.add_argument("--text", default=None, help="Tharu text to translate")
    ap.add_argument("--direction", default="both",
                    choices=["tharu_to_nepali", "tharu_to_english", "both"],
                    help="Translation direction (default: both)")
    ap.add_argument("--model-dir", default="facebook/mbart-large-50",
                    help="mBART model directory or HuggingFace model ID (default: base mBART-50)")
    ap.add_argument("--lexicon", default="data_acquisition/dictionary/out/lexicon.tsv",
                    help="NFDIN lexicon TSV for dictionary lookup")
    ap.add_argument("--interactive", action="store_true",
                    help="Interactive translation mode")
    ap.add_argument("--dict-only", action="store_true",
                    help="Dictionary lookup only (no model, instant)")
    args = ap.parse_args()

    lexicon = Path(args.lexicon)
    directions = (
        ["tharu_to_nepali", "tharu_to_english"] if args.direction == "both"
        else [args.direction]
    )

    lang_map = {
        "tharu_to_nepali": ("ne_NP", "ne_NP"),
        "tharu_to_english": ("ne_NP", "en_XX"),
    }

    if args.interactive:
        if args.dict_only:
            # Dict-only interactive
            tharu_to_ne, tharu_to_en = load_dictionary(lexicon)
            print(f"\n=== Dictionary Translator (no model) ===")
            print(f"Loaded: {len(tharu_to_ne)} Tharu→Nepali, {len(tharu_to_en)} Tharu→English\n")
            while True:
                try:
                    text = input("Tharu> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not text or text.lower() in ("quit", "exit", "q"):
                    break
                if "tharu_to_nepali" in directions:
                    print(f"  →Nepali:  {dict_translate(text, tharu_to_ne)}")
                if "tharu_to_english" in directions:
                    print(f"  →English: {dict_translate(text, tharu_to_en)}")
                print()
        else:
            interactive_mode(args.model_dir, lexicon, directions)
        return

    if not args.text:
        raise SystemExit("Provide --text or use --interactive mode")

    # Single translation
    tharu_to_ne, tharu_to_en = load_dictionary(lexicon)

    print(f"Input: {args.text}\n")

    for direction in directions:
        src, tgt = lang_map[direction]
        label = "Nepali" if tgt == "ne_NP" else "English"
        lookup = tharu_to_ne if tgt == "ne_NP" else tharu_to_en

        # Dictionary
        dict_result = dict_translate(args.text, lookup)
        print(f"Dict→{label}:  {dict_result}")

        # Model
        if not args.dict_only:
            try:
                model_result = model_translate(args.text, args.model_dir, src, tgt)
                print(f"mBART→{label}: {model_result}")
            except Exception as exc:
                print(f"mBART→{label}: ERROR: {exc}")
        print()


if __name__ == "__main__":
    main()
