"""Extract Tharu<->Nepali sentence pairs from the comparison tables of a Preeti-encoded thesis.

Source: Chapter.pdf — a Nepali-language linguistics thesis comparing Udaypure Tharu with Nepali.
Its prose is Nepali and therefore useless as Tharu training text, but it contains 41 side-by-side
comparison tables which are genuine parallel data. That matters because the project's MT corpus is
otherwise 100% dictionary word-pairs: BLEU computed on it measures lexical lookup, not translation.

The PDF has no table structure to read — `extract_text()` returns one flat line per visual row, so
cell boundaries have to be inferred. Three strategies are tried per row, in descending reliability:

  danda    row contains sentences terminated by `।`  -> split on it            (high confidence)
  gap      row splits into exactly 2 parts on 3+ spaces                        (medium)
  halves   neither works; split the word sequence at its midpoint              (low)

Nothing is auto-approved. Every pair is written with `reviewed=0` for a native speaker to confirm,
because a mis-split row silently produces a wrong translation pair, which is worse for BLEU than
having no pair at all.

ATTRIBUTION: excerpts from a third-party academic thesis. Research/citation use; cite the source and
do not redistribute the extracted pairs in an open corpus release without checking permission —
same footing as the NFDIN dictionary extracts.

Usage:
  python -m data_acquisition.dictionary.extract_chapter_pairs --pdf ../Chapter.pdf
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from .preeti import convert  # noqa: E402

TABLE_RE = re.compile(r"तालिका\s*नं")
SOURCE_RE = re.compile(r"^\s*स्रोत")
DEV_WORD = re.compile(r"[ऀ-ॿ]+")
GAP_RE = re.compile(r"\s{3,}")

THARU, NEPALI = "थारू", "नेपाली"

# Sub-header / label lines that are structure, not data. A single-term regex is not enough:
# real sub-headers combine these terms ("पुलिङ्ग स्त्रीलिङ्ग बहुवचन"), so a line is treated as
# noise when EVERY word in it is a structural term.
HEADER_TERMS = {
    "पुलिङ्ग", "स्त्रीलिङ्ग", "स्त्रीलङ्ग", "एक", "वचन", "एकवचन", "बहुवचन", "पुरुष",
    "कारक", "पक्ष", "काल", "क्र", "सं", "विभक्ति", "शब्दवर्ग", "थारू", "नेपाली",
    "भाषा", "पु", "स्त्री", "सरल", "तिर्थक", "अर्थ", "चिन्ह",
}


def _is_noise(line: str) -> bool:
    words = DEV_WORD.findall(line)
    return bool(words) and all(w in HEADER_TERMS for w in words)
# Leading row labels to strip (e.g. "प्रथम पुरुष  हम ... म ...")
LEAD_LABEL = re.compile(r"^\s*(प्रथम|द्वितीय|तृतीय|उत्तम|मध्यम|अन्य)\s*(पुरुष)?\s*")

# A caption states what is compared and names both languages in prose order, which is NOT the
# column order. Only a short line that is essentially just the column headings can be trusted.
CAPTION_WORDS = re.compile(r"तुलना|आधारमा|सम्बन्धी|अध्ययन|भेद")

# Grammatical labels that appear inside table cells, e.g. "(द्वि.पु.)", "(तृ.पु.)".
LABEL_CELL = re.compile(r"^\(?\s*[ऀ-ॿ]{1,4}\s*\.\s*[ऀ-ॿ]{1,4}\s*\.?\s*\)?$")


def _is_label(cell: str) -> bool:
    """True if the cell is a grammatical annotation rather than language data."""
    c = cell.strip()
    if not c or LABEL_CELL.match(c):
        return True
    if c.startswith("(") and c.endswith(")") and _words(c) <= 2:
        return True
    # a cell made only of abbreviations (every token contains a full stop)
    toks = [t for t in c.split() if t]
    return bool(toks) and all("." in t for t in toks)


def _words(s: str) -> int:
    return len(DEV_WORD.findall(s))


def _clean(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip(" \t-–—|")
    s = re.sub(r"^[०-९0-9]+[\.\)]\s*", "", s)        # leading row number
    # trailing grammatical annotation, e.g. "तिमी घर जान्छौ (द्वि.पु.)"
    s = re.sub(r"\s*\([^)]*\.[^)]*\)\s*$", "", s)
    return s.strip()


def split_row(row: str) -> Tuple[Optional[List[str]], str]:
    """Return (cells, method). cells is None when the row yields nothing usable."""
    row = LEAD_LABEL.sub("", row)

    if "।" in row:
        cells = [_clean(c) for c in row.split("।")]
        cells = [c for c in cells if _words(c) >= 1]
        if len(cells) >= 2:
            return cells, "danda"

    parts = [_clean(p) for p in GAP_RE.split(row)]
    parts = [p for p in parts if _words(p) >= 1]
    if len(parts) == 2:
        return parts, "gap"

    w = DEV_WORD.findall(row)
    if len(w) >= 4 and len(w) % 2 == 0:
        half = len(w) // 2
        return [" ".join(w[:half]), " ".join(w[half:])], "halves"
    return None, "unsplittable"


def pairs_from_cells(cells: List[str], tharu_first: bool, method: str
                     ) -> List[Tuple[str, str, str]]:
    """Map split cells to (tharu, nepali, confidence) pairs."""
    out: List[Tuple[str, str, str]] = []
    n = len(cells)
    if n == 2:
        a, b = cells
        t, ne = (a, b) if tharu_first else (b, a)
        conf = {"danda": "high", "gap": "medium", "halves": "low"}[method]
        out.append((t, ne, conf))
    elif n == 4:
        # two sub-columns per language (e.g. masculine / feminine)
        left, right = cells[:2], cells[2:]
        tt, nn = (left, right) if tharu_first else (right, left)
        for t, ne in zip(tt, nn):
            out.append((t, ne, "medium"))
    return out


def extract(pdf: Path) -> List[dict]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf))
    lines: List[Tuple[int, str]] = []
    for pi, page in enumerate(reader.pages):
        for raw in (page.extract_text() or "").splitlines():
            lines.append((pi + 1, convert(raw).strip()))

    rows: List[dict] = []
    i = 0
    table_no = 0
    while i < len(lines):
        if not TABLE_RE.search(lines[i][1]):
            i += 1
            continue
        table_no += 1
        page = lines[i][0]
        caption = lines[i + 1][1] if i + 1 < len(lines) else ""

        # Column order comes from the header row, NOT the caption — the caption names both
        # languages in prose order, which is frequently the reverse of the column order.
        tharu_first, order_src = True, "default"
        j = i + 1
        for k2 in range(i + 2, min(i + 7, len(lines))):
            h = lines[k2][1]
            if THARU in h and NEPALI in h and not CAPTION_WORDS.search(h) and _words(h) <= 12:
                tharu_first = h.index(THARU) < h.index(NEPALI)
                order_src, j = "header", k2
                break
        else:
            # No usable header; fall back to caption order and flag every pair as low confidence.
            cap = caption
            if THARU in cap and NEPALI in cap:
                tharu_first = cap.index(THARU) < cap.index(NEPALI)
                order_src = "caption"
            j = i + 1

        # Data rows run until the source note or the next table.
        k = j + 1
        body: List[str] = []
        while k < len(lines) and not SOURCE_RE.match(lines[k][1]) and not TABLE_RE.search(lines[k][1]):
            row = lines[k][1]
            k += 1
            if not row or _is_noise(row) or _words(row) < 2:
                continue
            body.append(row)

        # Some tables extract COLUMN-MAJOR: every Tharu sentence on its own line, then every
        # Nepali one, rather than the two languages side by side on a shared line. Splitting such
        # a line in half cuts a single sentence in two and pairs it with itself. Detect the shape
        # by counting sentences per line: one danda-terminated sentence per line and an even total
        # means the block is two stacked columns, so line i pairs with line i + n.
        sentences_per_line = [ln.count("।") for ln in body]
        column_major = (
            len(body) >= 4
            and len(body) % 2 == 0
            and all(c == 1 for c in sentences_per_line)
        )
        if column_major:
            half = len(body) // 2
            first, second = body[:half], body[half:]
            tt, nn = (first, second) if tharu_first else (second, first)
            for t_raw, n_raw in zip(tt, nn):
                t, ne = _clean(t_raw.replace("।", "")), _clean(n_raw.replace("।", ""))
                if _words(t) < 2 or _words(ne) < 2 or _is_label(t) or _is_label(ne):
                    continue
                rows.append({
                    "table_no": table_no, "page": page, "caption": caption,
                    "order_from": order_src, "tharu_first": int(tharu_first),
                    "tharu": t, "nepali": ne,
                    "method": "column", "confidence": "high" if order_src == "header" else "low",
                    "tharu_words": _words(t), "nepali_words": _words(ne),
                    "reviewed": "0",
                })
            i = k
            continue

        for row in body:
            cells, method = split_row(row)
            if not cells:
                continue
            cells = [c for c in cells if not _is_label(c)]
            if len(cells) not in (2, 4):
                continue
            for t, ne, conf in pairs_from_cells(cells, tharu_first, method):
                if _words(t) < 1 or _words(ne) < 1:
                    continue
                if _is_label(t) or _is_label(ne):
                    continue
                if order_src != "header":
                    conf = "low"          # column order unverified
                rows.append({
                    "table_no": table_no, "page": page, "caption": caption,
                    "order_from": order_src, "tharu_first": int(tharu_first),
                    "tharu": t, "nepali": ne,
                    "method": method, "confidence": conf,
                    "tharu_words": _words(t), "nepali_words": _words(ne),
                    "reviewed": "0",
                })
        i = k
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract Tharu<->Nepali pairs from Chapter.pdf tables.")
    ap.add_argument("--pdf", default="../Chapter.pdf")
    ap.add_argument("--out", default="data/parallel/chapter_pairs_review.csv")
    ap.add_argument("--merge-existing", default="data/parallel/chapter_pairs_review.csv",
                    help="preserve reviewed=1 decisions already made in this file")
    args = ap.parse_args()

    rows = extract(Path(args.pdf))
    if not rows:
        raise SystemExit("No pairs extracted.")

    # Deduplicate on the pair itself, keeping the highest-confidence occurrence.
    order = {"high": 0, "medium": 1, "low": 2}
    best: dict = {}
    for r in rows:
        key = (r["tharu"], r["nepali"])
        if key not in best or order[r["confidence"]] < order[best[key]["confidence"]]:
            best[key] = r

    # Never discard human review effort: carry over every reviewed=1 decision, and keep any
    # reviewed row this extraction no longer produces (a changed splitter must not silently
    # delete pairs a person already validated).
    kept_existing = carried = 0
    prev = Path(args.merge_existing)
    if prev.exists():
        with prev.open(encoding="utf-8-sig") as fh:
            for old in csv.DictReader(fh):
                if (old.get("reviewed") or "0").strip() != "1":
                    continue
                key = (old.get("tharu", ""), old.get("nepali", ""))
                if key in best:
                    best[key]["reviewed"] = "1"
                    carried += 1
                else:
                    m = old.get("method", "")
                    old["method"] = m if m.endswith("+kept") else m + "+kept"
                    # csv gives every field as text; restore the numeric types the fresh rows use
                    for f in ("table_no", "page", "tharu_words", "nepali_words"):
                        try:
                            old[f] = int(old.get(f, 0) or 0)
                        except ValueError:
                            old[f] = 0
                    best[key] = old
                    kept_existing += 1
        print(f"merged prior review: {carried} re-matched, {kept_existing} kept from old extraction")

    # Unreviewed first (that is the outstanding work), then by confidence.
    # table_no is an int for freshly extracted rows and a string for ones read back from CSV.
    rows = sorted(best.values(),
                  key=lambda r: (r.get("reviewed") == "1",
                                 order[r["confidence"]],
                                 int(r["table_no"])))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    from collections import Counter
    conf = Counter(r["confidence"] for r in rows)
    meth = Counter(r["method"] for r in rows)
    print(f"tables scanned      : {max(int(r['table_no']) for r in rows)}")
    print(f"unique pairs        : {len(rows)}")
    print(f"  by confidence     : {dict(conf)}")
    print(f"  by split method   : {dict(meth)}")
    multi = sum(1 for r in rows if r["tharu_words"] >= 3 and r["nepali_words"] >= 3)
    print(f"  >=3 words on both sides : {multi}")
    print(f"\nWrote {out}  (all reviewed=0 — confirm before use)")
    print("\nSample (highest confidence first):")
    for r in rows[:12]:
        print(f"  [{r['confidence']:<6}] {r['tharu'][:40]:<42} || {r['nepali'][:40]}")


if __name__ == "__main__":
    main()
