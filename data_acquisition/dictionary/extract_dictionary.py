"""Extract a structured lexicon from the NFDIN (2023) Tharu-Nepali-English Dictionary PDF.

Entry format (Unicode Devanagari body):
    <Tharu headword> /<IPA>/ <ne-POS> <Nepali gloss> <en-POS> <English gloss>
e.g.  अनुरोध /ʌnurodʰ/ ना. अनुरोध, आग्रि n. request, appeal

Outputs (into --out dir):
  lexicon.tsv                 headword, ipa, pos_ne, nepali_gloss, pos_en, english_gloss, book_page
  tharu_nepali_pairs.tsv      tharu<TAB>nepali        (seed for the MT corpus, §4.4)
  pronunciation_lexicon.tsv   tharu<TAB>ipa           (G2P / lexicon aid for ASR)
  NOTICE.txt                  copyright/usage notice

COPYRIGHT / USE: the dictionary permits research citation and quotation, but NOT wholesale
reproduction without the publisher's (NFDIN) permission. These extracts are for model training and
thesis use. Do NOT republish them as part of the open CC-BY-SA corpus without NFDIN's written
permission. The MT pairs are therefore written OUTSIDE data/ by default and are git-ignored.

Usage:
  python -m data_acquisition.dictionary.extract_dictionary \
      --pdf "Tharu Dictionary Final_kbieavz.pdf" --out data_acquisition/dictionary/out
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Optional

DEV = r"ऀ-ॿ"
# A new entry: starts with a Devanagari headword, then /IPA/, then the rest.
ENTRY_RE = re.compile(rf"^([{DEV}][{DEV}‌‍\-]*)\s*/([^/]+)/\s*(.*)$")
# Nepali POS abbreviations seen in the book (Devanagari, end with '.'): ना. वि. वि.वि. अ.वि. स.वि. सं. etc.
NE_POS_RE = re.compile(rf"^((?:[{DEV}]+\.)+(?:[{DEV}]+\.)*)\s*(.*)$")
# English POS tokens that mark the start of the English side.
EN_POS = ["intranv.", "tranv.", "adv.", "adj.", "num.", "pron.", "conj.", "interj.",
          "prep.", "n.", "v."]
FIRST_LATIN_RE = re.compile(r"[A-Za-z]")


def _split_ne_en(rest: str):
    """Split the post-IPA remainder into (ne_pos, nepali_gloss, en_pos, english_gloss)."""
    m = FIRST_LATIN_RE.search(rest)
    ne_part = rest[: m.start()].strip() if m else rest.strip()
    en_part = rest[m.start():].strip() if m else ""

    ne_pos = ""
    nm = NE_POS_RE.match(ne_part)
    if nm:
        ne_pos, ne_gloss = nm.group(1).strip(), nm.group(2).strip()
    else:
        ne_gloss = ne_part
    ne_gloss = ne_gloss.strip(" ,;।")

    en_pos = ""
    for tok in EN_POS:
        if en_part.startswith(tok):
            en_pos, en_part = tok, en_part[len(tok):].strip()
            break
    en_gloss = en_part.strip(" ,;.")
    return ne_pos, ne_gloss, en_pos, en_gloss


def parse_pdf(pdf_path: str | Path) -> List[Dict[str, str]]:
    from pypdf import PdfReader  # local import keeps module light

    reader = PdfReader(str(pdf_path))
    entries: List[Dict[str, str]] = []
    current: Optional[Dict[str, str]] = None
    book_page = ""

    for page in reader.pages:
        text = page.extract_text() or ""
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.isdigit():            # running page-number header
                book_page = line
                continue
            m = ENTRY_RE.match(line)
            if m:
                if current:
                    entries.append(current)
                head, ipa, rest = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
                ne_pos, ne_gloss, en_pos, en_gloss = _split_ne_en(rest)
                current = {
                    "headword": head, "ipa": ipa,
                    "pos_ne": ne_pos, "nepali_gloss": ne_gloss,
                    "pos_en": en_pos, "english_gloss": en_gloss,
                    "book_page": book_page,
                }
            elif current:
                # continuation line: append to whichever gloss side it belongs to
                if FIRST_LATIN_RE.search(line) and not re.search(rf"[{DEV}]", line):
                    current["english_gloss"] = (current["english_gloss"] + " " + line).strip()
                else:
                    current["nepali_gloss"] = (current["nepali_gloss"] + " " + line).strip(" ,;।")
        # page boundary does not end an entry; continuations may cross pages
    if current:
        entries.append(current)
    return entries


def write_outputs(entries: List[Dict[str, str]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "lexicon.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["headword", "ipa", "pos_ne", "nepali_gloss", "pos_en", "english_gloss", "book_page"])
        for e in entries:
            w.writerow([e["headword"], e["ipa"], e["pos_ne"], e["nepali_gloss"],
                        e["pos_en"], e["english_gloss"], e["book_page"]])

    # MT seed: Tharu headword -> Nepali gloss (skip empty / identical-only when desired)
    n_pairs = 0
    with (out_dir / "tharu_nepali_pairs.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        for e in entries:
            if e["headword"] and e["nepali_gloss"]:
                # take the first Nepali sense as the primary pair
                nepali = e["nepali_gloss"].split(",")[0].strip()
                if nepali:
                    w.writerow([e["headword"], nepali])
                    n_pairs += 1

    n_pron = 0
    with (out_dir / "pronunciation_lexicon.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        for e in entries:
            if e["headword"] and e["ipa"]:
                w.writerow([e["headword"], e["ipa"]])
                n_pron += 1

    (out_dir / "NOTICE.txt").write_text(
        "Derived from: Chaudhari, B., Chaudhari, B., Chaudhari, S. and Chaudhari, N. (2023)\n"
        "Tharu-Nepali-English Dictionary. Lalitpur: NFDIN (Adivasi Janajati Utthan Rastriya\n"
        "Pratisthan). ISBN 978-9937-9556-1-4.\n\n"
        "USE: research/training and citation only. The dictionary permits review and research\n"
        "quotation but NOT wholesale reproduction without NFDIN's permission. Do NOT redistribute\n"
        "these extracts as part of an open corpus without written permission from NFDIN.\n",
        encoding="utf-8")

    print(f"entries parsed     : {len(entries)}")
    print(f"MT pairs written   : {n_pairs}")
    print(f"pronunciation rows : {n_pron}")
    print(f"outputs in         : {out_dir}/")


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract lexicon from the NFDIN Tharu dictionary PDF.")
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out", default="data_acquisition/dictionary/out")
    args = ap.parse_args()
    entries = parse_pdf(args.pdf)
    write_outputs(entries, Path(args.out))


if __name__ == "__main__":
    main()
