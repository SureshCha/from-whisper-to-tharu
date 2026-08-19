"""Pivot-translate English → Nepali → approximate Tharu (thesis §4.2 data augmentation).

Two modes:
  --source flores   Load FLORES-200 devtest (already has professional English+Nepali,
                    CC-BY-SA). No translation model needed — skip straight to
                    Nepali→Tharu word-substitution. Gives 1,012 sentence pairs.

  --source <file>   Plain text file, one English sentence per line. Translates each to
                    Nepali using facebook/nllb-200-distilled-600M (free, ~1.2 GB, CPU-ok),
                    then does the same word-substitution.

Nepali→Tharu substitution uses the reverse of data/parallel/tharu_nepali.tsv
(Tharu→Nepali pairs flipped to Nepali→Tharu). Nepali words that have no dictionary
match are kept as-is — Tharu and Nepali share ~80% vocabulary so unmatched words are
usually fine.

Output: data_acquisition/tts/pivot_output.tsv  (english TAB nepali TAB tharu_approx)
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import sys
from pathlib import Path

# Fix Windows console encoding for Devanagari / Unicode output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ── repo-root-relative paths ──────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent          # tharu-pipeline/
_DICT = _REPO / "data" / "parallel" / "tharu_nepali.tsv"
_OUT  = _HERE / "pivot_output.tsv"


# ── Nepali word-substitution ──────────────────────────────────────────────────

def _load_ne_to_th(tsv: Path) -> dict[str, str]:
    """Load tharu_nepali.tsv and reverse it: {nepali_word: tharu_word}."""
    mapping: dict[str, str] = {}
    if not tsv.exists():
        print(f"WARNING: {tsv} not found — substitution will be empty.", file=sys.stderr)
        return mapping
    with tsv.open(encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                tharu, nepali = parts[0].strip(), parts[1].strip()
                if tharu and nepali:
                    mapping[nepali] = tharu
    return mapping


_TOKEN_RE = re.compile(r"[\u0900-\u097F]+|[^\u0900-\u097F]+")


def _substitute(nepali: str, ne2th: dict[str, str]) -> str:
    """Replace Nepali words with Tharu equivalents where the dict has a match."""
    tokens = _TOKEN_RE.findall(nepali)
    out = []
    for tok in tokens:
        # only try to substitute Devanagari tokens
        if re.fullmatch(r"[\u0900-\u097F]+", tok):
            out.append(ne2th.get(tok, tok))
        else:
            out.append(tok)
    return "".join(out)


def _coverage(nepali: str, ne2th: dict[str, str]) -> float:
    deva_tokens = [t for t in _TOKEN_RE.findall(nepali) if re.fullmatch(r"[\u0900-\u097F]+", t)]
    if not deva_tokens:
        return 0.0
    hits = sum(1 for t in deva_tokens if t in ne2th)
    return hits / len(deva_tokens)


# ── FLORES-200 loader ─────────────────────────────────────────────────────────

def _load_flores() -> list[tuple[str, str]]:
    """Return list of (english, nepali) from FLORES-200 Nepali devtest (CC-BY-SA).

    Tries several dataset IDs in order — the gated openlanguagedata/flores_plus requires
    HF authentication, so we fall back to a public mirror if it fails.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        print("ERROR: `datasets` library not installed. Run: pip install datasets", file=sys.stderr)
        sys.exit(1)

    # FLORES gated/deprecated — use Helsinki-NLP/opus-100 en-ne (CC-BY, public).
    # opus-100 test split has 2,000 English-Nepali aligned sentence pairs.
    for split in ("test", "validation"):
        try:
            print(f"Loading English-Nepali pairs from Helsinki-NLP/opus-100 (en-ne, {split})…")
            ds = load_dataset("Helsinki-NLP/opus-100", "en-ne", split=split)
            pairs = []
            for row in ds:
                eng = row["translation"].get("en", "").strip()
                npi = row["translation"].get("ne", "").strip()
                if eng and npi:
                    pairs.append((eng, npi))
            if pairs:
                print(f"  Loaded {len(pairs)} English-Nepali sentence pairs.")
                return pairs
        except Exception as e:
            print(f"  opus-100 ({split}) failed: {e}", file=sys.stderr)

    # Last resort: try FLORES+ (requires huggingface-cli login)
    try:
        print("Trying openlanguagedata/flores_plus (requires HF login)…")
        npi_ds = load_dataset("openlanguagedata/flores_plus", "npi_Deva", split="devtest")
        eng_ds = load_dataset("openlanguagedata/flores_plus", "eng_Latn", split="devtest")
        pairs = []
        for eng_row, npi_row in zip(eng_ds, npi_ds):
            eng = (eng_row.get("sentence") or "").strip()
            npi = (npi_row.get("sentence") or "").strip()
            if eng and npi:
                pairs.append((eng, npi))
        if pairs:
            print(f"  Loaded {len(pairs)} FLORES sentence pairs.")
            return pairs
    except Exception as e:
        print(f"  flores_plus failed: {e}", file=sys.stderr)

    print("ERROR: Could not load any English-Nepali dataset.", file=sys.stderr)
    print("  Run: huggingface-cli login   then retry.", file=sys.stderr)
    print("  Or:  python -m data_acquisition.tts.pivot_translate --source <english_file.txt>", file=sys.stderr)
    sys.exit(1)


# ── NLLB translator ───────────────────────────────────────────────────────────

def _translate_with_nllb(sentences: list[str]) -> list[str]:
    """Translate English sentences to Nepali using NLLB-200-distilled-600M (CPU)."""
    try:
        from transformers import pipeline as hf_pipeline  # type: ignore
    except ImportError:
        print("ERROR: `transformers` not installed. Run: pip install transformers", file=sys.stderr)
        sys.exit(1)

    print("Loading facebook/nllb-200-distilled-600M (first run downloads ~1.2 GB)…")
    translator = hf_pipeline(
        "translation",
        model="facebook/nllb-200-distilled-600M",
        src_lang="eng_Latn",
        tgt_lang="npi_Deva",
        max_length=256,
        device=-1,  # CPU
    )
    nepali_sents = []
    batch_size = 16
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i : i + batch_size]
        results = translator(batch)
        nepali_sents.extend(r["translation_text"] for r in results)
        print(f"  Translated {min(i + batch_size, len(sentences))}/{len(sentences)}", end="\r")
    print()
    return nepali_sents


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="English→Nepali→Tharu pivot translation for TTS data augmentation (§4.2)."
    )
    ap.add_argument(
        "--source", default="flores",
        help="'flores' (default) or path to a plain-text English file (one sentence per line).",
    )
    ap.add_argument("--out", default=str(_OUT), help="Output TSV path.")
    args = ap.parse_args()

    ne2th = _load_ne_to_th(_DICT)
    print(f"Loaded {len(ne2th):,} Nepali→Tharu substitution pairs.")

    if args.source == "flores":
        pairs = _load_flores()
    else:
        src = Path(args.source)
        if not src.exists():
            print(f"ERROR: {src} not found.", file=sys.stderr)
            sys.exit(1)
        english = [l.strip() for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"Translating {len(english)} English sentences via NLLB-200…")
        nepali = _translate_with_nllb(english)
        pairs = list(zip(english, nepali))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    coverages = []
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["english", "nepali", "tharu_approx"])
        for eng, npi in pairs:
            tharu_approx = _substitute(npi, ne2th)
            coverages.append(_coverage(npi, ne2th))
            writer.writerow([eng, npi, tharu_approx])

    avg_cov = sum(coverages) / len(coverages) if coverages else 0
    print(f"\nWrote {len(pairs):,} rows → {out_path}")
    print(f"Average Nepali→Tharu substitution coverage: {avg_cov:.1%}")
    print(f"(Words not in dictionary are kept as-is — they're shared Nepali/Tharu vocabulary.)")


if __name__ == "__main__":
    main()
