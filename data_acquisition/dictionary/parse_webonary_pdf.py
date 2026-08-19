"""Parse browser-printed Webonary MP-Tharu dictionary PDFs and extract Tharu-Nepali pairs.

Webonary (webonary.org/mp-tharu) blocks automated scrapers (Cloudflare) but works fine in a
real browser. The user saved each browse page via File > Print > Save as PDF. This script reads
all those PDFs and extracts Tharu headword → Nepali definition pairs.

Source: Mid-Eastern Tharu Dictionary © 2016 SIL International (research/thesis use only).
Do NOT redistribute in open CC-BY-SA releases.

PDF entry format after null-byte stripping (verified by inspection):
  Case 1 (null-compressed): parts split on 2+ spaces →
      parts[0] = "HEADWORD POS."   parts[1] = "NEPALI DEFINITION"
      (the single null byte \x00 before POS becomes one space after stripping)

  Case 2 (explicit spacing): parts split on 2+ spaces →
      parts[0] = "HEADWORD"   parts[1] = "POS."   parts[2] = "NEPALI DEFINITION"

Cross-reference lines (no Nepali definition after double-space — skip):
  "THARU_WORD DIALECT_NUM OTHER_THARU_WORD"

Usage:
    python -m data_acquisition.dictionary.parse_webonary_pdf
    python -m data_acquisition.dictionary.parse_webonary_pdf \\
        --pdf-dir "C:\\Users\\...\\Documents\\Data Science" \\
        --out data_acquisition/dictionary/out/webonary_tharu_nepali.tsv \\
        --append data/parallel/tharu_nepali.tsv

Output:
    data_acquisition/dictionary/out/webonary_tharu_nepali.tsv
        Columns: tharu_word TAB nepali_gloss TAB pos TAB source
    data/parallel/tharu_nepali.tsv  (new Webonary pairs appended, duplicates skipped)
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import os
import re
import sys
from pathlib import Path

# Fix Windows console encoding for Devanagari output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent.parent
_DEFAULT_PDF_DIR = _REPO.parent  # one level above tharu-pipeline/

_DEFAULT_OUT = _HERE / "out" / "webonary_tharu_nepali.tsv"
_DEFAULT_PAIRS = _REPO / "data" / "parallel" / "tharu_nepali.tsv"

# ── Noise patterns to skip ────────────────────────────────────────────────────
_NOISE_PATTERNS = [
    re.compile(r"^Mid-Eastern Tharu Dictionary"),
    re.compile(r"^Tharu[\xa0\s]*-[\xa0\s]*Nepali Dictionary"),
    re.compile(r"©.*SIL"),
    re.compile(r"SIL Global"),
    re.compile(r"Webonary\.org"),
    re.compile(r"Terms of Service"),
    re.compile(r"^E n g l i s h"),
    re.compile(r"^Overview Search Dictionary"),
    re.compile(r"^Link Help"),
    re.compile(r"^न\s*े\s*पाली\s*$"),       # "नेपाली" nav header
    re.compile(r"^Page \d+ of \d+"),
    re.compile(r"^https?://"),
    re.compile(r"^\d+/\d+/\d+"),             # date stamps from print
    re.compile(r"^\s*$"),                    # blank
    # Letter navigation bar (a line of single Devanagari chars separated by spaces)
    re.compile(r"^[\u0900-\u097F](?:\s+[\u0900-\u097F]){5,}\s*$"),
    # Pagination numbers  "1 2 3 ... 41 >"
    re.compile(r"^[\d\s\.>]+$"),
]

# ── POS recognition ───────────────────────────────────────────────────────────
# Patterns for a complete POS field (occupies its own split-segment in Case 2)
# or embedded at the tail of the headword segment (Case 1).
# POS examples: ना., व., वि., क्रि., व.वो., प.स., . व., . ना., .
_DEVA = r"[\u0900-\u097F]"
_DEVA_ABBR = rf"{_DEVA}{{1,8}}"                         # up to 8 Devanagari chars
_POS_TOKEN = rf"\.?\s*{_DEVA_ABBR}\."                   # optional leading dot + abbrev + dot
_POS_COMPOUND = rf"(?:{_POS_TOKEN}\s*){{1,4}}"          # one to four POS tokens
_POS_LAT_SUFFIX = r"(?:\s*(?:sfx|pfx|m\.|f\.|n\.))?"   # optional Latin grammar tag

# Full POS pattern (used for Case 2 where POS is a standalone segment)
_POS_FULL_RE = re.compile(
    rf"^({_POS_COMPOUND}{_POS_LAT_SUFFIX}|\.)\s*$"
)

# POS suffix in headword segment (Case 1): space + POS at end of string
_POS_SUFFIX_RE = re.compile(
    rf"\s+({_POS_COMPOUND}{_POS_LAT_SUFFIX}|\.)\s*$"
)

# Definition must start with Devanagari
_DEVA_START_RE = re.compile(rf"^{_DEVA}")

# Stripping qualifiers from definitions
_STRIP_RE = re.compile(
    r"\s*\((?:syn|sem\.\s*domains|cf|ant|see):.*$", re.DOTALL
)


def _is_noise(line: str) -> bool:
    s = line.strip()
    return any(p.search(s) for p in _NOISE_PATTERNS)


def _clean_headword(raw: str) -> str:
    """Extract primary Tharu headword from raw field (may have dialect variants)."""
    # Take only the first variant (before '/')
    primary = raw.split("/")[0].strip()
    # Remove dialect annotations in parentheses: (१ २ ३), (नेपाली आगन्तुक शब्द), etc.
    primary = re.sub(r"\s*\([^)]*\)\s*", "", primary).strip()
    # Remove trailing punctuation (but keep leading - for bound forms like '-अइ')
    primary = primary.rstrip(" ,;:")
    return primary


def _clean_definition(raw: str) -> str:
    """Strip (syn:...), (sem. domains:...), (cf:...) qualifiers from definition."""
    return _STRIP_RE.sub("", raw).strip()


def _parse_line(line: str) -> tuple[str, str, str] | None:
    """
    Parse one cleaned line into (headword, pos, definition) or return None.

    Two cases handled:
      Case 1: parts = ["HEADWORD POS.", "DEFINITION", ...]
      Case 2: parts = ["HEADWORD", "POS.", "DEFINITION", ...]
    """
    # Strip null bytes (PDF encoding artefact)
    line = line.replace("\x00", "").strip()
    if not line:
        return None

    # Split on 2+ consecutive spaces (the reliable separator)
    parts = re.split(r"\s{2,}", line)

    headword = pos = defn = ""

    # ── Case 2: POS is a standalone middle segment ───────────────────────────
    if len(parts) >= 3:
        pos_cand = parts[1].strip()
        def_cand = parts[2].strip()
        if _POS_FULL_RE.match(pos_cand) and _DEVA_START_RE.match(def_cand):
            headword = parts[0].strip()
            pos = pos_cand
            defn = def_cand

    # ── Case 1: POS embedded at end of parts[0] ─────────────────────────────
    if not defn and len(parts) >= 2:
        def_cand = parts[1].strip()
        if _DEVA_START_RE.match(def_cand):
            m = _POS_SUFFIX_RE.search(parts[0])
            if m:
                pos = m.group(1).strip()
                headword = parts[0][: m.start()].strip()
                defn = def_cand

    if not headword or not defn:
        return None

    # Validate headword contains Devanagari (or starts with - for bound forms)
    if not re.search(r"[\u0900-\u097F]", headword):
        return None

    return _clean_headword(headword), pos, _clean_definition(defn)


def _extract_entries_from_text(text: str) -> list[dict]:
    """Parse entries from raw PDF text of one or more pages."""
    entries = []
    lines = text.splitlines()

    # Merge continuation lines: a continuation line does not start a new entry.
    # New entries start with Devanagari, '-', or '+'. Continuation lines are the
    # tail of wrapped (syn:...) or (sem. domains:...) blocks.
    merged: list[str] = []
    for raw_line in lines:
        stripped = raw_line.replace("\x00", "").strip()
        if not stripped:
            continue
        if _is_noise(stripped):
            continue
        first_char = stripped[0]
        is_new_entry = (
            bool(re.match(r"[\u0900-\u097F\-\+]", first_char))
        )
        if is_new_entry:
            merged.append(stripped)
        elif merged:
            merged[-1] += " " + stripped

    for line in merged:
        result = _parse_line(line)
        if result is None:
            continue
        headword, pos, definition = result
        if not headword or not definition:
            continue
        # Definition must have Devanagari content
        if not re.search(r"[\u0900-\u097F]", definition):
            continue
        entries.append({
            "tharu_word": headword,
            "nepali_gloss": definition,
            "pos": pos,
            "source": "webonary_sil2016",
        })

    return entries


def load_existing_pairs(tsv: Path) -> set[tuple[str, str]]:
    """Load existing Tharu-Nepali pairs as a set for dedup."""
    pairs: set[tuple[str, str]] = set()
    if not tsv.exists():
        return pairs
    with tsv.open(encoding="utf-8-sig") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                th, ne = parts[0].strip(), parts[1].strip()
                if th and ne:
                    pairs.add((th, ne))
    return pairs


def parse_pdfs(pdf_dir: Path) -> list[dict]:
    """Parse all Webonary PDFs in pdf_dir and return extracted entries."""
    try:
        import pypdf  # type: ignore
    except ImportError:
        print("ERROR: pypdf not installed. Run: pip install pypdf", file=sys.stderr)
        sys.exit(1)

    pattern = str(pdf_dir / "Mid-Eastern Tharu Dictionary*Tharu*Nepali*.pdf")
    pdf_files = sorted(glob.glob(pattern))

    if not pdf_files:
        print(f"ERROR: No PDFs matching 'Mid-Eastern Tharu Dictionary*' found in:\n  {pdf_dir}",
              file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(pdf_files)} Webonary PDF(s) in {pdf_dir}")

    all_entries: list[dict] = []
    for i, pdf_path in enumerate(pdf_files, 1):
        fname = os.path.basename(pdf_path)
        try:
            import pypdf as _pypdf
            reader = _pypdf.PdfReader(pdf_path)
            page_count = len(reader.pages)
            combined_text = "\n".join(
                reader.pages[p].extract_text() or "" for p in range(page_count)
            )
            entries = _extract_entries_from_text(combined_text)
            all_entries.extend(entries)
            print(f"  [{i:02d}/{len(pdf_files)}] {fname} ({page_count}p) → {len(entries)} entries")
        except Exception as e:
            print(f"  [{i:02d}/{len(pdf_files)}] {fname} → ERROR: {e}", file=sys.stderr)

    return all_entries


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Parse browser-printed Webonary PDFs → Tharu-Nepali word pairs."
    )
    ap.add_argument(
        "--pdf-dir",
        default=str(_DEFAULT_PDF_DIR),
        help=f"Folder with 'Mid-Eastern Tharu Dictionary*.pdf' files (default: {_DEFAULT_PDF_DIR})",
    )
    ap.add_argument(
        "--out",
        default=str(_DEFAULT_OUT),
        help="Output TSV (4 cols: tharu_word, nepali_gloss, pos, source).",
    )
    ap.add_argument(
        "--append",
        default=str(_DEFAULT_PAIRS),
        help="Path to tharu_nepali.tsv to append new pairs to (deduplicated).",
    )
    ap.add_argument(
        "--no-append", action="store_true",
        help="Write --out only; do not modify tharu_nepali.tsv.",
    )
    args = ap.parse_args()

    pdf_dir = Path(args.pdf_dir)
    out_path = Path(args.out)
    pairs_path = Path(args.append)

    print("Webonary PDF parser — Mid-Eastern Tharu Dictionary (© SIL International 2016)")
    print("=" * 70)
    print("NOTE: Research/thesis use only. Do NOT redistribute extracted data.")
    print("=" * 70)
    print()

    all_entries = parse_pdfs(pdf_dir)
    print(f"\nTotal entries extracted: {len(all_entries):,}")

    if not all_entries:
        print("\nNo entries found. Check --pdf-dir path and PDF format.", file=sys.stderr)
        sys.exit(1)

    # Show a few samples
    print("\nSample entries (first 5):")
    for e in all_entries[:5]:
        print(f"  {e['tharu_word']!r:30s} | {e['pos']:12s} | {e['nepali_gloss'][:50]!r}")

    # Deduplicate against existing pairs
    existing = load_existing_pairs(pairs_path) if not args.no_append else set()
    new_entries = []
    dup_count = 0
    seen = set(existing)
    for e in all_entries:
        key = (e["tharu_word"], e["nepali_gloss"])
        if key in seen:
            dup_count += 1
        else:
            new_entries.append(e)
            seen.add(key)

    print(f"\nDuplicates already in tharu_nepali.tsv: {dup_count:,}")
    print(f"New pairs to add: {len(new_entries):,}")

    # Write full output TSV (all Webonary entries, including dups, for reference)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["tharu_word", "nepali_gloss", "pos", "source"], delimiter="\t"
        )
        writer.writeheader()
        writer.writerows(all_entries)
    print(f"\nFull Webonary output: {out_path}")

    # Append new pairs to tharu_nepali.tsv
    if not args.no_append and new_entries:
        pairs_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not pairs_path.exists() or pairs_path.stat().st_size == 0
        with pairs_path.open("a", encoding="utf-8", newline="") as fh:
            writer2 = csv.writer(fh, delimiter="\t")
            if write_header:
                writer2.writerow(["tharu", "nepali"])
            for e in new_entries:
                writer2.writerow([e["tharu_word"], e["nepali_gloss"]])
        print(f"Appended {len(new_entries):,} new pairs → {pairs_path}")
        print(f"tharu_nepali.tsv now has ~{len(existing) + len(new_entries):,} unique pairs")
    elif args.no_append:
        print("--no-append: tharu_nepali.tsv not modified.")
    else:
        print("No new pairs to add (all already in tharu_nepali.tsv).")

    print("\nNext steps:")
    print("  python -m data_acquisition.tts.pivot_translate --source flores")
    print("  python -m data_acquisition.tts.extract_tts_sentences")
    print("  python -m data_acquisition.tts.generate_synthetic --input data_acquisition/tts/tharu_sentences.txt")
    print("  python -m src.data_prep.run_all --config configs/data.yaml")


if __name__ == "__main__":
    main()
