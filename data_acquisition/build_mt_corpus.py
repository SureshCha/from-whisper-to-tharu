"""Assemble the parallel MT corpus from all available Tharu data sources.

Combines NFDIN dictionary pairs, reviewed metadata sentence pairs, and reviewed sentence pairs
extracted from the comparison tables of a third-party linguistics thesis (Chapter.pdf), into the
TSV files the training pipeline reads.

Output format is `tharu <TAB> other <TAB> split <TAB> provenance`:
  * columns 1-2 are the pair, exactly as before;
  * column 3 is the split. `src/mt/corpus.load_pairs` READS this column, so it must contain a real
    split name — it is written explicitly here using that module's own hash function, so behaviour
    is identical to the previous implicit behaviour but is now auditable;
  * column 4 is provenance. `load_pairs` ignores columns past the third, so this rides along
    harmlessly and lets any pair be traced to its source (or a whole source be retracted).

Provenance matters here beyond bookkeeping: the Chapter.pdf pairs are **Udaypure (Kochila) Tharu**,
a different dialect from the Kathariya speech corpus, and are third-party excerpts with their own
citation requirements. They are therefore pinned to the TRAIN split by default — mixing a different
dialect into the H2 test set would make BLEU measure something the rest of the thesis does not.

Outputs:
  data/parallel/tharu_nepali.tsv  — Tharu->Nepali pairs (word-level + sentence-level)
  data/parallel/tharu_english.tsv — Tharu->English pairs (from NFDIN english_gloss)

Usage:
  python -m data_acquisition.build_mt_corpus
  python -m data_acquisition.build_mt_corpus --chapter-pairs data/parallel/chapter_pairs_review.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Reuse the loader's own split function so the writer and reader can never drift apart.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.mt.corpus import _hash_split  # noqa: E402

ZERO_WIDTH = ("‌", "‍")

CONFIDENCE_ORDER = {"high": 0, "medium": 1, "low": 2}


class Row:
    """One parallel pair plus where it came from."""

    __slots__ = ("tharu", "other", "provenance", "split")

    def __init__(self, tharu: str, other: str, provenance: str, split: Optional[str] = None):
        self.tharu = tharu
        self.other = other
        self.provenance = provenance
        self.split = split or _hash_split(tharu)

    def key(self) -> Tuple[str, str]:
        return (self.tharu, self.other)


def _normalise(text: str) -> str:
    text = text.strip()
    for z in ZERO_WIDTH:
        text = text.replace(z, "")
    return text


def load_nfdin_pairs(lexicon_tsv: Path, drop_corrupt: bool = True,
                     split: Optional[str] = None) -> Tuple[List[Row], List[Row], Counter]:
    """Return (nepali_rows, english_rows, stats) from the NFDIN lexicon.

    Two extraction faults are handled differently, because they are different in kind:

      * headwords carry a spurious `ु` before a nasalisation mark — unambiguous, so `repair()`
        undoes it (205 bad -> 10);
      * `nepali_gloss` was extracted through a broken font ToUnicode map that collapses several
        distinct characters onto `ि`. That is irreversible, so corrupt glosses are DISCARDED
        rather than repaired. Detection is partial: a corruption that happens to yield a legal
        character sequence (`नक्षत्र` -> `नक्षि`) is invisible here and survives. The residual rate
        is a stated limitation, not something this function can fix.

    The English column is Latin script and unaffected by the fault.
    """
    from data_acquisition.tts.text_quality import check, repair

    ne_rows: List[Row] = []
    en_rows: List[Row] = []
    stats: Counter = Counter()

    with lexicon_tsv.open("r", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            hw = _normalise(repair(row.get("headword", "")))
            if not hw:
                continue
            if drop_corrupt and not check(hw)[0]:
                stats["dropped_bad_headword"] += 1
                continue

            ne_gloss = row.get("nepali_gloss", "").strip()
            if ne_gloss:
                first_ne = _normalise(repair(ne_gloss.split(",")[0]))
                if first_ne and first_ne != hw:
                    if drop_corrupt and not check(first_ne)[0]:
                        stats["dropped_corrupt_gloss"] += 1
                    else:
                        ne_rows.append(Row(hw, first_ne, "nfdin_dictionary", split))

            en_gloss = row.get("english_gloss", "").strip()
            if en_gloss:
                first_en = en_gloss.split(",")[0].strip()
                if first_en:
                    en_rows.append(Row(hw, first_en, "nfdin_dictionary", split))

    return ne_rows, en_rows, stats


def held_out_split_map(manifest_dir: Path) -> dict:
    """Map normalised Tharu text -> 'val'/'test' for every held-out ASR utterance.

    A sentence-level (tharu, nepali) pair whose Tharu side is one of these utterances must be
    pinned to the SAME split when it enters the MT corpus. Without this, `_hash_split` makes an
    independent decision keyed on the Tharu text alone — if it happened to bucket the pair as
    "train", the MT model would train on the correct translation of a sentence that is supposed to
    be held out for the end-to-end pipeline test (H3) and for MT evaluation (H2). This is the same
    class of leak fixed earlier for the TTS-synthesis corpus, here for human-provided translations.
    """
    import json
    out = {}
    for split in ("val", "test"):
        p = manifest_dir / f"{split}.jsonl"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out[_normalise(json.loads(line)["text"])] = split
    return out


def load_metadata_pairs(metadata_csv: Path, manifest_dir: Optional[Path] = None) -> Tuple[List[Row], Counter]:
    """Sentence-level Tharu->Nepali pairs from reviewed metadata rows."""
    rows: List[Row] = []
    stats: Counter = Counter()
    if not metadata_csv.exists():
        return rows, stats

    held_out = held_out_split_map(manifest_dir) if manifest_dir else {}

    with metadata_csv.open("r", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r.get("reviewed", "0").strip() != "1":
                continue
            tharu = _normalise(r.get("text", ""))
            nepali = _normalise(r.get("nepali_text", ""))
            if not (tharu and nepali):
                continue
            pinned = held_out.get(tharu)
            if pinned:
                stats[f"pinned_{pinned}"] += 1
            rows.append(Row(tharu, nepali, "metadata_reviewed", pinned))
    return rows, stats


def load_chapter_pairs(csv_path: Path, min_confidence: str, split: str,
                       include_unreviewed: bool) -> Tuple[List[Row], Counter]:
    """Reviewed Tharu->Nepali pairs from the Chapter.pdf comparison tables.

    Only rows a human has confirmed (`reviewed=1`) are admitted, matching the corpus-wide rule that
    machine-derived text never enters training on its own authority. A mis-split table row yields a
    confidently WRONG translation pair, which damages BLEU more than omitting it would.
    """
    rows: List[Row] = []
    available: Counter = Counter()
    if not csv_path.exists():
        return rows, available

    limit = CONFIDENCE_ORDER[min_confidence]
    with csv_path.open("r", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            conf = (r.get("confidence") or "low").strip()
            reviewed = (r.get("reviewed") or "0").strip() == "1"
            available[f"{conf}/{'reviewed' if reviewed else 'unreviewed'}"] += 1
            if not reviewed:
                # Confidence is a triage aid for the reviewer, so it only gates UNREVIEWED rows.
                # A human confirmation outranks the splitter's guess: a low-confidence pair that
                # someone has actually read is better evidence than a high-confidence one nobody has.
                if not include_unreviewed or CONFIDENCE_ORDER.get(conf, 2) > limit:
                    continue
            tharu = _normalise(r.get("tharu", ""))
            nepali = _normalise(r.get("nepali", ""))
            if not tharu or not nepali:
                continue
            tag = f"chapter_pdf:{conf}" + ("" if reviewed else ":UNREVIEWED")
            rows.append(Row(tharu, nepali, tag, split))
    return rows, available


def drop_identity_pairs(rows: List[Row]) -> Tuple[List[Row], int]:
    """Remove pairs whose two sides are the same string.

    A pair that is identical on both sides is not a translation by definition — in this corpus it
    is a table sub-header ("पुलिङ्ग स्त्रीलिङ्ग") that survived extraction. Training on these
    teaches the model to copy its input. The NFDIN loader already applies the same rule per-gloss;
    this generalises it to every source.
    """
    import re as _re

    def norm(s: str) -> str:
        return _re.sub(r"[\s।]+", "", s)

    kept = [r for r in rows if norm(r.tharu) != norm(r.other)]
    return kept, len(rows) - len(kept)


def deduplicate(rows: List[Row]) -> List[Row]:
    """Remove duplicate pairs, keeping the first (highest-priority source) occurrence."""
    seen = set()
    out: List[Row] = []
    for r in rows:
        k = r.key()
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def write_tsv(rows: List[Row], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        for r in rows:
            fh.write(f"{r.tharu}\t{r.other}\t{r.split}\t{r.provenance}\n")
    return len(rows)


def _summarise(rows: List[Row], label: str) -> None:
    prov = Counter(r.provenance for r in rows)
    split = Counter(r.split for r in rows)
    print(f"  {label}: {len(rows):,} pairs")
    for k, v in prov.most_common():
        print(f"      {k:<28} {v:>7,}")
    print(f"      splits: {dict(split)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Assemble parallel MT corpus from all Tharu sources.")
    ap.add_argument("--lexicon", default="data_acquisition/dictionary/out/lexicon.tsv")
    ap.add_argument("--metadata", default="data/metadata.realonly.csv")
    ap.add_argument("--chapter-pairs", default="data/parallel/chapter_pairs_review.csv",
                    help="reviewed output of extract_chapter_pairs.py")
    ap.add_argument("--chapter-min-confidence", default="medium",
                    choices=["high", "medium", "low"])
    ap.add_argument("--chapter-split", default="train", choices=["train", "val", "test", "hash"],
                    help="split to pin Chapter.pdf pairs to (default train — different dialect)")
    ap.add_argument("--chapter-include-unreviewed", action="store_true",
                    help="admit rows nobody has confirmed (NOT for reported results)")
    ap.add_argument("--keep-corrupt", action="store_true",
                    help="keep dictionary glosses that fail the orthographic check (not advised: "
                         "they become corrupted BLEU references)")
    ap.add_argument("--dictionary-split", default="hash",
                    choices=["hash", "train", "val", "test"],
                    help="'hash' keeps dictionary pairs spread across all splits (default). Set to "
                         "'train' once enough human-verified sentence pairs exist to form val/test, "
                         "so H2 is never scored against dictionary glosses.")
    ap.add_argument("--manifest-dir", default="data/manifests_realonly",
                    help="val/test manifests to check for held-out text before admitting a "
                         "metadata sentence pair, so a human translation of a test utterance can "
                         "never be hash-split into training")
    ap.add_argument("--out-dir", default="data/parallel")
    args = ap.parse_args()

    lexicon, metadata = Path(args.lexicon), Path(args.metadata)
    manifest_dir = Path(args.manifest_dir) if args.manifest_dir else None
    out_dir = Path(args.out_dir)

    ne_rows: List[Row] = []
    en_rows: List[Row] = []

    # Source 1 — NFDIN dictionary (word level)
    if lexicon.exists():
        dict_split = None if args.dictionary_split == "hash" else args.dictionary_split
        nfdin_ne, nfdin_en, stats = load_nfdin_pairs(
            lexicon, drop_corrupt=not args.keep_corrupt, split=dict_split)
        ne_rows.extend(nfdin_ne)
        en_rows.extend(nfdin_en)
        print(f"NFDIN dictionary  : {len(nfdin_ne):,} Tharu->Nepali, {len(nfdin_en):,} Tharu->English")
        for k, v in stats.most_common():
            print(f"      {k:<26} {v:>6}")
        if stats.get("dropped_corrupt_gloss"):
            print("      (font ToUnicode fault in the source PDF — irreversible, so discarded.")
            print("       Detection is partial; some corrupt glosses that remain legal survive.)")
    else:
        print(f"NFDIN lexicon not found at {lexicon}")

    # Source 2 — reviewed metadata (sentence level, the project's own corpus)
    meta_rows, meta_stats = load_metadata_pairs(metadata, manifest_dir)
    print(f"Metadata reviewed : {len(meta_rows):,} sentence-level Tharu->Nepali")
    for k, v in meta_stats.most_common():
        print(f"      {k:<26} {v:>6}  (pinned to that split; excluded from the hash-split pool)")
    ne_rows.extend(meta_rows)

    # Source 3 — Chapter.pdf comparison tables (sentence level, Udaypure dialect)
    ch_split = None if args.chapter_split == "hash" else args.chapter_split
    ch_rows, available = load_chapter_pairs(
        Path(args.chapter_pairs), args.chapter_min_confidence,
        ch_split or "train", args.chapter_include_unreviewed,
    )
    if available:
        print(f"Chapter.pdf tables: {len(ch_rows):,} admitted "
              f"(min confidence={args.chapter_min_confidence}, split={args.chapter_split})")
        for k in sorted(available):
            print(f"      available {k:<22} {available[k]:>5}")
        if not ch_rows and not args.chapter_include_unreviewed:
            print("      -> none admitted yet: review chapter_pairs_review.csv and set reviewed=1")
    ne_rows.extend(ch_rows)

    ne_rows, n_identity = drop_identity_pairs(ne_rows)
    en_rows, _ = drop_identity_pairs(en_rows)
    if n_identity:
        print(f"\nDropped {n_identity} identical-both-sides pair(s) — table headers, not translations.")

    ne_rows = deduplicate(ne_rows)
    en_rows = deduplicate(en_rows)

    ne_path = out_dir / "tharu_nepali.tsv"
    en_path = out_dir / "tharu_english.tsv"
    write_tsv(ne_rows, ne_path)
    write_tsv(en_rows, en_path)

    print("\n" + "=" * 58)
    print("MT CORPUS SUMMARY")
    print("=" * 58)
    _summarise(ne_rows, f"Tharu->Nepali  -> {ne_path}")
    _summarise(en_rows, f"Tharu->English -> {en_path}")
    sent = sum(1 for r in ne_rows if r.provenance != "nfdin_dictionary")
    print(f"\n  sentence-level (non-dictionary) Tharu->Nepali pairs: {sent:,}")
    if sent == 0:
        print("  WARNING: every pair is a dictionary word pair, so H2's BLEU would measure")
        print("           lexical lookup rather than translation. Add sentence pairs before")
        print("           reporting H2.")
    print("\nTrain with:")
    print("  python -m src.mt.train_mbart --config configs/mbart50.yaml")


if __name__ == "__main__":
    main()
