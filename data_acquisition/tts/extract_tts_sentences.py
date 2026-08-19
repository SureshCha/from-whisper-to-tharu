"""Aggregate all available Tharu text into one deduplicated sentence file for TTS synthesis.

Sources (in priority order):
  1. pivot_output.tsv  — FLORES-200 English+Nepali pivot-translated to approx Tharu
  2. chitwania_tharu_sentences.txt  — Bible narratives (Chitwania dialect, Devanagari)
  3. Education...REVIEWED.csv  — reviewed interview transcripts (Dangaura dialect)
  4. data/metadata.csv  — all reviewed audio transcripts (any length)
  5. Chapter.pdf  — linguistics thesis tables with parallel Tharu/Nepali sentences
     (Preeti legacy font encoding → converted to Unicode Devanagari inline)
     Also writes chapter_pairs.tsv for the MT parallel corpus.

Output:
  data_acquisition/tts/tharu_sentences.txt  — one Tharu sentence per line, deduplicated
  data_acquisition/tts/chapter_pairs.tsv    — Tharu TAB Nepali pairs from Chapter.pdf
"""
from __future__ import annotations

import csv
import io
import random
import re
import sys

# Fix Windows console encoding for Devanagari / Unicode output.
# reconfigure() mutates the existing stream. Re-wrapping with TextIOWrapper instead would detach
# and later close the underlying buffer if this module is imported after another module already
# wrapped stdout — which raises "I/O operation on closed file" at interpreter shutdown.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent

_PIVOT_TSV   = _HERE / "pivot_output.tsv"
_CHITWANIA   = _REPO / "data_acquisition" / "dictionary" / "out" / "chitwania_tharu_sentences.txt"
_EDU_REVIEW  = _REPO / "data" / "drafts" / "Education amidst Pandemic _ Tharu Language_drafts_REVIEWED.csv"
_METADATA    = _REPO / "data" / "metadata.csv"
_CHAPTER_PDF = _REPO.parent / "Chapter.pdf"

_OUT_SENTS   = _HERE / "tharu_sentences.txt"
_OUT_PAIRS   = _HERE / "chapter_pairs.tsv"

SEED = 42
MIN_WORDS = 3  # minimum Devanagari word count to keep a sentence


# ── Preeti → Unicode Devanagari conversion ────────────────────────────────────
# Standard Preeti font character mapping (public domain knowledge).
_PREETI_MAP: dict[str, str] = {
    # vowels / matras
    "a": "ा", "A": "ा", "f": "ि", "F": "ी", "u": "ु", "U": "ू",
    "o": "ो", "O": "ौ", "e": "े", "E": "ै", ";": "ः", ":": "ः",
    "'" : "ु", '"': "ू",
    # consonants
    "s": "स", "S": "श", "z": "ष",
    "d": "द", "D": "ड", "6": "ट", "7": "ठ",
    "t": "त", "T": "थ", "^": "ट", "&": "ठ",
    "g": "ग", "G": "घ", "n": "न", "N": "ण",
    "k": "क", "K": "ख", "l": "ल", "L": "ळ",
    "j": "ज", "J": "झ", "h": "ह", "H": "ह",
    "r": "र", "R": "र्", "m": "म", "M": "म्",
    "b": "ब", "B": "भ", "p": "प", "P": "फ",
    "v": "व", "V": "व", "y": "य", "Y": "य",
    "c": "च", "C": "छ", "q": "ट्", "Q": "ड्",
    "x": "क्ष", "X": "क्ष",
    # digits
    "0": "०", "1": "१", "2": "२", "3": "३", "4": "४",
    "5": "५", "6": "६", "7": "७", "8": "८", "9": "९",
    # special
    "w": "ध", "W": "ढ",
    "ä": "ञ", "ë": "ङ",
    "!": "!", "@": "२", "#": "ण", "$": "र्", "%": "%",
    "^": "ट", "*": "ा", "(": "(", ")": ")",
    "-": "-", "_": "्", "=": "=", "+": "+",
    "[": "े", "{": "ै", "]": "ो", "}": "ौ",
    "|": "।", "\\": "्",
    "`": "ँ", "~": "ँ",
    "<": ",", ">": ".",
    "/": "ं", "?": "?",
    # standalone vowels (start of word)
    "c": "च", "i": "इ", "I": "ई",
    "Z": "श्र", "ä": "ञ",
    # halant
    "_": "्",
}

# Additional multi-char Preeti sequences
_PREETI_MULTI: list[tuple[str, str]] = [
    ("If", "ि"),  ("IF", "ी"),
    ("cf", "आ"), ("cF", "आ"),
    ("sf", "का"), ("sF", "की"),
    ("uf", "गा"),
    ("wf", "धा"), ("rf", "चा"),
    ("lj", "वि"), ("ljw", "विध"),
]


def preeti_to_unicode(text: str) -> str:
    """Best-effort Preeti→Unicode conversion for Nepali/Tharu PDF text."""
    # Apply multi-char rules first (order matters)
    for preeti_seq, uni in _PREETI_MULTI:
        text = text.replace(preeti_seq, uni)
    # Then single-char
    result = []
    for ch in text:
        result.append(_PREETI_MAP.get(ch, ch))
    return "".join(result)


def _is_devanagari(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097F]", text))


def _word_count(text: str) -> int:
    return len(re.findall(r"[\u0900-\u097F]+", text))


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# Characters that are definite signs of garbled Preeti/OCR output — not valid in Devanagari text
_GARBAGE_RE = re.compile(r"[¿ţșḷ\x00-\x08\x0b\x0e-\x1f\u00C0-\u00FF\u0100-\u024F]|%s|!=|[\\|]")
# Also reject if non-Devanagari chars make up >30% of the total chars
_HIGH_LATIN_RE = re.compile(r"[A-Za-z0-9]")


def _is_clean_tharu(text: str) -> bool:
    """Return True if text looks like genuine Devanagari (Tharu/Nepali), not garbled output."""
    if _GARBAGE_RE.search(text):
        return False
    deva_chars = len(re.findall(r"[\u0900-\u097F]", text))
    latin_chars = len(_HIGH_LATIN_RE.findall(text))
    total = len(text.replace(" ", ""))
    if total == 0:
        return False
    # More than 20% non-Devanagari non-punctuation = suspect
    if latin_chars > 0 and latin_chars / total > 0.20:
        return False
    return deva_chars > 0


# ── Source 1: pivot_output.tsv ────────────────────────────────────────────────

def load_pivot(min_words: int = MIN_WORDS) -> list[str]:
    if not _PIVOT_TSV.exists():
        print("  pivot_output.tsv not found — run pivot_translate.py first.")
        return []
    sents = []
    with _PIVOT_TSV.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            th = _clean(row.get("tharu_approx", ""))
            if _word_count(th) >= min_words:
                sents.append(th)
    return sents


# ── Source 2: chitwania_tharu_sentences.txt ───────────────────────────────────

def load_chitwania(min_words: int = MIN_WORDS) -> list[str]:
    if not _CHITWANIA.exists():
        print(f"  {_CHITWANIA.name} not found — skipping.")
        return []
    sents = []
    for line in _CHITWANIA.read_text(encoding="utf-8").splitlines():
        line = _clean(line)
        # strip bare Bible references like "1:1" or "Genesis"
        line = re.sub(r"^\d+:\d+\s*", "", line)
        if _is_devanagari(line) and _word_count(line) >= min_words:
            sents.append(line)
    return sents


# ── Source 3: Education REVIEWED.csv ─────────────────────────────────────────

def load_education(min_words: int = MIN_WORDS) -> list[str]:
    if not _EDU_REVIEW.exists():
        print(f"  Education REVIEWED.csv not found — skipping.")
        return []
    sents = []
    with _EDU_REVIEW.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("reviewed", "0")).strip() in ("1", "True", "true"):
                text = _clean(row.get("text", ""))
                if _word_count(text) >= min_words:
                    sents.append(text)
    return sents


# ── Source 4: metadata.csv ────────────────────────────────────────────────────

def load_metadata(min_words: int = 1) -> list[str]:
    if not _METADATA.exists():
        print("  metadata.csv not found — skipping.")
        return []
    sents = []
    with _METADATA.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("reviewed", "0")).strip() in ("1", "True", "true"):
                text = _clean(row.get("text", ""))
                if _word_count(text) >= min_words:
                    sents.append(text)
    return sents


# ── Source 5: Chapter.pdf (Preeti→Unicode, table extraction) ─────────────────

def load_chapter_pdf() -> tuple[list[str], list[tuple[str, str]]]:
    """Returns (tharu_sentences, [(tharu, nepali), ...]) from grammar comparison tables."""
    if not _CHAPTER_PDF.exists():
        print(f"  {_CHAPTER_PDF} not found — skipping.")
        return [], []

    try:
        import pypdf  # type: ignore
    except ImportError:
        print("  pypdf not installed (pip install pypdf) — skipping Chapter.pdf.")
        return [], []

    reader = pypdf.PdfReader(str(_CHAPTER_PDF))
    tharu_sents: list[str] = []
    pairs: list[tuple[str, str]] = []

    # Tables in this PDF have two columns: Tharu (left) | Nepali (right)
    # We detect them by looking for lines that contain two Preeti-encoded segments
    # separated by whitespace of ≥3 spaces (column gap in the extracted text).
    col_split = re.compile(r" {3,}")

    for page in reader.pages:
        raw = page.extract_text() or ""
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            # Convert from Preeti
            converted = preeti_to_unicode(line)
            parts = col_split.split(converted, maxsplit=1)
            if len(parts) == 2:
                left = _clean(parts[0])
                right = _clean(parts[1])
                if _word_count(left) >= MIN_WORDS and _word_count(right) >= MIN_WORDS:
                    pairs.append((left, right))
                    tharu_sents.append(left)
            elif _word_count(converted) >= MIN_WORDS:
                tharu_sents.append(_clean(converted))

    return tharu_sents, pairs


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    all_sents: list[str] = []
    counts: dict[str, int] = {}

    print("Loading sources…")

    sents = load_pivot()
    counts["pivot (FLORES)"] = len(sents)
    all_sents.extend(sents)

    sents = load_chitwania()
    counts["chitwania_tharu_sentences.txt"] = len(sents)
    all_sents.extend(sents)

    sents = load_education()
    counts["Education REVIEWED.csv"] = len(sents)
    all_sents.extend(sents)

    sents = load_metadata()
    counts["metadata.csv"] = len(sents)
    all_sents.extend(sents)

    ch_sents, ch_pairs = load_chapter_pdf()
    counts["Chapter.pdf (Preeti→Unicode)"] = len(ch_sents)
    all_sents.extend(ch_sents)

    # Write chapter pairs for MT corpus
    if ch_pairs:
        _OUT_PAIRS.parent.mkdir(parents=True, exist_ok=True)
        with _OUT_PAIRS.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, delimiter="\t")
            writer.writerow(["tharu", "nepali"])
            for th, ne in ch_pairs:
                writer.writerow([th, ne])
        print(f"  Wrote {len(ch_pairs)} Tharu↔Nepali pairs → {_OUT_PAIRS.name}")

    # Deduplicate, filter garbled text, shuffle, write
    before_filter = len([s for s in all_sents if s])
    unique = list(dict.fromkeys(s for s in all_sents if s and _is_clean_tharu(s)))
    print(f"  {'Garbled/non-Devanagari filtered':<40} {before_filter - len(dict.fromkeys(s for s in all_sents if s)):>5}")
    random.seed(SEED)
    random.shuffle(unique)

    _OUT_SENTS.parent.mkdir(parents=True, exist_ok=True)
    _OUT_SENTS.write_text("\n".join(unique), encoding="utf-8")

    print("\n── Sentence counts by source ──")
    for src, n in counts.items():
        print(f"  {src:<40} {n:>5}")
    print(f"  {'Duplicates removed':<40} {len(all_sents)-len(unique):>5}")
    print(f"  {'TOTAL':<40} {len(unique):>5}")
    print(f"\nWrote → {_OUT_SENTS}")


if __name__ == "__main__":
    main()
