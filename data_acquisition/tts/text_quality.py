"""Validity checks for Devanagari text before it is used as a training label.

Motivation (thesis §4.2 / "Technical Challenges Encountered"): the synthetic-augmentation corpus
was assembled partly from a PDF whose Tharu text is encoded in the legacy **Preeti** font. Preeti
is a byte-level font hack, not an encoding, so a naive character map produces sequences that are
valid Unicode code points but *orthographically impossible* Devanagari. Those sequences render as
plausible-looking text, pass a "contains Devanagari" test, and are silently unusable as ASR labels.

The original guard (`extract_tts_sentences._is_clean_tharu`) tested only for Latin characters and a
fixed bad-character list, and therefore accepted 47.6% of the synthetic corpus as clean when it was
not. The checks below test *orthographic well-formedness* instead, which is what actually fails.

Every check returns a named reason so the audit trail can report WHY a row was rejected rather than
just how many were.

Usage:
  python -m data_acquisition.tts.text_quality --self-test
  python -m data_acquisition.tts.text_quality --text "रामकी घर जाइत बा"
"""
from __future__ import annotations

import argparse
import io
import re
import sys
from typing import List, Tuple

# Windows console cannot encode Devanagari under cp1252.
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ── Devanagari orthography ────────────────────────────────────────────────────
# Dependent signs (matras, anusvara, visarga, candrabindu, virama). These attach to a preceding
# consonant. A *word* can never begin with one — if it does, the byte stream was mis-decoded.
DEPENDENT_SIGNS = set("ािीुूृेैोौ"  # ा ि ी ु ू ृ े ै ो ौ
                      "ंःँ्ॉ")                                # ं ः ँ ् ॉ

# Vowel matras only — two in a row is orthographically impossible (unlike ि+ं which is legal).
VOWEL_MATRAS = "ािीुूृेैोौ"

DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
DEVANAGARI_WORD_RE = re.compile(r"[ऀ-ॿ][ऀ-ॿ‌‍]*")
DOUBLE_MATRA_RE = re.compile(f"[{VOWEL_MATRAS}][{VOWEL_MATRAS}]")

# Latin-1 Supplement / Latin Extended-A/B. Preeti mis-decoding characteristically emits these
# (¿, ¡, ½, ţ, ș, å …). Genuine Tharu/Nepali text never contains them.
LATIN_EXTENDED_RE = re.compile(r"[¡-ɏ]")

# Symbols that appear when a font hack is read as text, or when UI/markup strings leak in.
ASCII_SYMBOL_RE = re.compile(r"[=!@#$%^&*_~|<>\\{}\[\]]")

REPLACEMENT_CHAR = "�"          # � — a decode already failed upstream
DIGIT_RUN_RE = re.compile(r"[\d०-९]{5,}")

# Thresholds. Fractions rather than absolute counts, because utterance length varies widely.
MAX_ORPHAN_MATRA_FRAC = 0.25         # >=25% of words starting with a dependent sign
MAX_LATIN_FRAC = 0.20                # >20% Latin chars means it is not Devanagari text
MIN_DEVANAGARI_WORDS = 1


def check(text: str) -> Tuple[bool, List[str]]:
    """Return (is_valid, reasons). `reasons` is empty iff the text is usable as a training label."""
    reasons: List[str] = []
    text = (text or "").strip()

    words = DEVANAGARI_WORD_RE.findall(text)
    if len(words) < MIN_DEVANAGARI_WORDS:
        return False, ["no_devanagari"]

    if REPLACEMENT_CHAR in text:
        reasons.append("replacement_char")

    orphans = sum(1 for w in words if w[0] in DEPENDENT_SIGNS)
    if orphans / len(words) >= MAX_ORPHAN_MATRA_FRAC:
        reasons.append("orphan_matra")

    if DOUBLE_MATRA_RE.search(text):
        reasons.append("double_matra")

    if LATIN_EXTENDED_RE.search(text):
        reasons.append("latin_extended")

    if ASCII_SYMBOL_RE.search(text):
        reasons.append("ascii_symbols")

    if DIGIT_RUN_RE.search(text):
        reasons.append("digit_run")

    non_space = len(re.sub(r"\s", "", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if non_space and latin / non_space > MAX_LATIN_FRAC:
        reasons.append("latin_heavy")

    return (not reasons), reasons


def is_valid(text: str) -> bool:
    return check(text)[0]


# ── repair ────────────────────────────────────────────────────────────────────
# One systematic PDF-extraction artefact in the NFDIN lexicon inserts a spurious `ु` before a
# nasalisation or visarga mark: `कहाुँ` for `कहाँ`, `दुुःख` for `दुःख`. The result is an impossible
# two-matra sequence, so undoing it is unambiguous.
#
# NOTE: this repairs ONLY that artefact. The lexicon's `nepali_gloss` column suffers a DIFFERENT
# and unrepairable fault — the PDF's embedded font carries a wrong ToUnicode mapping, so several
# distinct characters (त्र, व, ड, द्द, ह) all extract as `ि`. That is many-to-one, i.e. information
# destroyed at extraction; both pypdf and poppler reproduce it identically. Corrupt glosses can be
# detected and discarded, never reconstructed.
_SPURIOUS_U = re.compile(r"([ािीूृेैोौु])ु(?=[ँं ः])")


def repair(text: str) -> str:
    """Undo the known, unambiguous extraction artefacts. Returns text unchanged if none apply."""
    if not text:
        return text
    prev = None
    while prev != text:                       # `ुुः` needs two passes
        prev = text
        text = _SPURIOUS_U.sub(r"\1", text)
    return text


# ── self-test ─────────────────────────────────────────────────────────────────

# Real rows from data/metadata.csv — the first is a hand-verified Tharu sentence, the rest are
# actual synthetic rows that the *old* filter accepted.
_GOOD = [
    "रामकी घर जाइत बा",
    "बल्ल बल्ल स्कुल जैती रहल लार्का कोरोना के कारण लेक रुकपर्तिन",
    "अहाँ के किस्म के बर्मसा सब चे",
]
_BAD = [
    ("२=!=२ झोलतंोसळ विश्रनोइि०ि ं ट्ुल६ विश्रनोइि०िाळर ःडाघध", "orphan_matra"),
    ("ोिो, थोिो ौै -ोळ, तळ् ःजैगिद", "orphan_matra"),
    ("कहक े याको अगमव�ावाह कहलइ हसे एक जन सङहा�त", "replacement_char"),
    ("आलतलंशत ःक्षिोस लट्मोि गौ लट्मोिकब ागिौगो क।लट्मोि ंक्षोकाो किौघ५ .", "orphan_matra"),
    ("लुंळ, ौलघबंि - २)ट)्, यि¿ ेिइिि ं गोकिनळ", "orphan_matra"),
    ("%s:जोड जाँचमा त्रुटि", "ascii_symbols"),
    ("", "no_devanagari"),
]


def _self_test() -> int:
    failures = 0
    print("── should PASS ──")
    for t in _GOOD:
        ok, why = check(t)
        print(f"  {'OK  ' if ok else 'FAIL'}  {t[:60]}" + ("" if ok else f"   <- {why}"))
        failures += (not ok)
    print("\n── should FAIL ──")
    for t, expect in _BAD:
        ok, why = check(t)
        hit = (not ok) and expect in why
        print(f"  {'OK  ' if hit else 'FAIL'}  [{','.join(why) or '-'}] {t[:52]}")
        failures += (not hit)
    print(f"\n{'PASS' if failures == 0 else f'{failures} FAILURE(S)'}")
    return failures


def main() -> None:
    ap = argparse.ArgumentParser(description="Check Devanagari text is usable as a training label.")
    ap.add_argument("--text", help="single string to check")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        raise SystemExit(1 if _self_test() else 0)
    if not args.text:
        raise SystemExit("--text is required (or use --self-test)")
    ok, why = check(args.text)
    print(f"valid   : {ok}")
    print(f"reasons : {', '.join(why) if why else '(none)'}")


if __name__ == "__main__":
    main()
