"""Preeti (legacy Nepali font) -> Unicode Devanagari converter.

Preeti is a font hack, not an encoding: the bytes are Latin code points and the glyphs are supplied
by the embedded font. A PDF typeset in Preeti therefore *renders* correct Devanagari while its
extractable text is Latin gibberish (`kl/R5]b Ps M kl/ro` displays as `परिच्छेद एक : परिचय`).

A flat character map is not sufficient, because Preeti is a *visual* layout and Unicode is a
*logical* one. Two reorderings are required:

  1. `l` (ि) is typed BEFORE the consonant it attaches to; in Unicode it follows.
       kl/ = k + l + /  ->  प + ि + र  ->  परि
  2. `{` (र् / reph) is typed AFTER the syllable it rides over; in Unicode it precedes.
       ubf{ = u + b + f + {  ->  ग + द + ा + र्  ->  गर्दा

Two visual vowel pairs must also be composed: ा+े -> ो and ा+ै -> ौ.

Verified against page 1 of Chapter.pdf (Bhandari, Udaypure Tharu linguistics thesis), whose
rendered text is known from a screenshot. Run `--self-test` to re-check.
"""
from __future__ import annotations

import argparse
import re
import sys
from typing import List

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Multi-character sequences. Applied in this order, with longer keys first (the sort is stable, so
# equal-length entries keep the order written here — `i7`/`i6` must be tried before `if`).
MULTI: List[tuple[str, str]] = [
    ("cf}", "औ"), ("cf]", "ओ"),
    ("O{", "ई"),          # MUST precede `{`->र् : `nfO{` is लाई, not ल+ा+इ+र्
    ("i7", "ष्ठ"), ("i6", "ष्ट"), ("if", "ष"),   # ष is typed as the digraph `if`
    ("0f", "ण"),                                  # likewise ण
    # `m` is a modifier key that changes the preceding consonant
    ("Qm", "क्त"), ("em", "झ"), ("qm", "क्र"), ("km", "फ"), ("pm", "ऊ"),
    ("cf", "आ"), ("If", "क्ष"), ("1f", "ज्ञ"),
    ("Tj", "त्व"), ("R5", "च्छ"),
]

# Single characters.
SINGLE = {
    # consonants
    "s": "क", "v": "ख", "u": "ग", "3": "घ", "ª": "ङ",
    "r": "च", "5": "छ", "h": "ज", "´": "झ", "~": "ञ्",
    "6": "ट", "7": "ठ", "8": "ड", "9": "ढ", "0": "ण",
    "t": "त", "y": "थ", "b": "द", "w": "ध", "g": "न",
    "k": "प", "km": "फ", "a": "ब", "e": "भ", "d": "म",
    "o": "य", "/": "र", "n": "ल", "j": "व",
    "z": "श", "i": "ष", ";": "स", "x": "ह",
    # independent vowels
    "c": "अ", "O": "इ", "P": "ए", "C": "ऋ", "p": "उ", "U": "ऊ", "I": "ई",
    # dependent signs
    "f": "ा", "l": "ि", "L": "ी", "'": "ु", "’": "ु",
    '"': "ू", "[": "ृ", "]": "े", "}": "ै", "F": "ँ", "+": "ं", "M": "ः",
    "\\": "्", "{": "र्",          # reph, reordered below
    "¿": "रू", "%": "५",
    # half-forms Preeti gives their own key
    "G": "न्", "Z": "श्", "A": "ब्", "W": "ध्", "Q": "त्त", "R": "च्", "E": "भ्",
    "B": "द्य", "V": "ख्", "S": "क्", "N": "ल्", "D": "म्", "H": "ज्",
    "T": "त्", "Y": "थ्", "J": "व्", "?": "रु",
    # digits
    "!": "१", "@": "२", "#": "३", "$": "४", "^": "६", "&": "७",
    "*": "८", "(": "९", ")": "०",
    # punctuation / brackets (Preeti puts parentheses on the hyphen and underscore keys)
    ".": "।", "=": ".", ",": ",", "Ù": "।", "<": "?", ">": ".",
    "-": "(", "_": ")",
    # further conjunct keys
    "q": "त्र", "«": "्र", "|": "्र", ":": "स्", "2": "द्द", "»": "द्घ",
    "å": "द्व", "K": "प्", "÷": "/",
    # `¥` is the EYELASH reph (गर्‍यो), which unlike `{` stays put. It is mapped to a sentinel so
    # the reph reordering pass cannot pick it up, then restored in _compose_vowels.
    "¥": "", "§": "ट्ट",  # स§ामा = सट्टामा
    # quotation marks (Preeti keeps its own opening/closing pairs)
    "…": "‘", "Ú": "’", "æ": "“", "Æ": "”",
}

DEV_CONS = "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह"
VIRAMA = "्"
REPH = "र्"


def _map_chars(text: str) -> str:
    for src, dst in sorted(MULTI, key=lambda kv: -len(kv[0])):
        text = text.replace(src, dst)
    return "".join(SINGLE.get(ch, ch) for ch in text)


def _reorder_i_matra(text: str) -> str:
    """Move ि rightwards past the consonant cluster it precedes (Preeti visual -> Unicode logical)."""
    out: List[str] = []
    i = 0
    while i < len(text):
        if text[i] == "ि":
            j = i + 1
            cluster: List[str] = []
            # consume one full consonant cluster: C (+ virama + C)*
            while j < len(text) and text[j] in DEV_CONS:
                cluster.append(text[j]); j += 1
                if j < len(text) and text[j] == VIRAMA:
                    cluster.append(text[j]); j += 1
                else:
                    break
            if cluster:
                out.extend(cluster); out.append("ि"); i = j
                continue
        out.append(text[i]); i += 1
    return "".join(out)


def _reorder_reph(text: str) -> str:
    """Move र् leftwards to before the consonant cluster it rides over."""
    out: List[str] = []
    i = 0
    while i < len(text):
        if text.startswith(REPH, i):
            # walk back over any dependent signs, then one consonant cluster
            k = len(out)
            while k > 0 and out[k - 1] not in DEV_CONS:
                k -= 1
            if k > 0:
                k -= 1                                   # the consonant itself
                while k > 0 and out[k - 1] == VIRAMA:    # keep conjuncts intact
                    k -= 2
                out.insert(k, REPH)
                i += len(REPH)
                continue
        out.append(text[i]); i += 1
    return "".join(out)


def _compose_vowels(text: str) -> str:
    text = text.replace("", "र्‍")      # eyelash reph, after reordering has run
    text = text.replace("ाे", "ो").replace("ाै", "ौ").replace("अा", "आ")
    # A half-form (consonant + virama) cannot carry a dependent vowel: the Preeti half-form key was
    # used where the full consonant was meant. `न्ाम` -> `नाम`, `भ्ाषा` -> `भाषा`.
    text = re.sub(r"्(?=[ािीुूृेैोौ])", "", text)
    # A dependent sign repeated immediately is impossible; keep one.
    return re.sub(r"([ािीुूृेैोौंःँ])\1+", r"\1", text)


def convert(text: str) -> str:
    """Convert one Preeti-encoded string to Unicode Devanagari."""
    t = _map_chars(text)
    t = _reorder_i_matra(t)
    t = _reorder_reph(t)
    return _compose_vowels(t)


# Ground truth read off a rendered screenshot of Chapter.pdf page 1.
_CASES = [
    # `M` is visarga (ः), which renders like a colon — the PDF really does use it as one.
    ("kl/R5]b Ps M kl/ro", "परिच्छेद एक ः परिचय"),
    ("!=! cWoogsf] k[i7e\"ld", "१.१ अध्ययनको पृष्ठभूमि"),
    ("efiff ljrf/ ljlgdosf] ;fwg xf] .", "भाषा विचार विनिमयको साधन हो ।"),
    ("efiff dfgj hLjgsf] dxQd pknlAw xf] .", "भाषा मानव जीवनको महत्तम उपलब्धि हो ।"),
    ("ubf{", "गर्दा"),
    ("yf¿ efiff", "थारू भाषा"),
    # Regressions found by Suresh ("some of them are placed up and down"):
    ("efiffnfO{", "भाषालाई"),   # `O{` is ई — not इ followed by a reph
    ("zAbnfO{", "शब्दलाई"),
    ("/ftf] ufO{", "रातो गाई"),
    ("cEof;", "अभ्यास"),        # `E` is भ् (half-form), not ऐ
    ("cEo:t", "अभ्यस्त"),
    ("gfd", "नाम"),             # half-form + matra -> full consonant + matra
    ("k|To]s", "प्रत्येक"),
]


def _self_test() -> int:
    bad = 0
    for src, want in _CASES:
        got = convert(src)
        ok = got == want
        bad += not ok
        print(f"  {'OK  ' if ok else 'FAIL'}  {src}")
        if not ok:
            print(f"        want: {want}")
            print(f"        got : {got}")
    print(f"\n{len(_CASES)-bad}/{len(_CASES)} passed")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Preeti-encoded text to Unicode Devanagari.")
    ap.add_argument("--text")
    ap.add_argument("--pdf", help="convert a PDF's extracted text")
    ap.add_argument("--page", type=int, default=1)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        raise SystemExit(1 if _self_test() else 0)
    if args.pdf:
        from pypdf import PdfReader
        raw = PdfReader(args.pdf).pages[args.page - 1].extract_text() or ""
        print(convert(raw))
        return
    if not args.text:
        raise SystemExit("--text, --pdf or --self-test required")
    print(convert(args.text))


if __name__ == "__main__":
    main()
