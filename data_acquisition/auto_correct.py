"""Two-stage automated correction of Tharu draft transcripts, ahead of human review.

WHAT THIS IS AND IS NOT
-----------------------
This tool cannot hear the audio. It therefore CANNOT verify what a speaker actually said, and it
never tries to guess replacement words freely. What it does is *orthographic normalisation* and
*mechanical artifact repair*:

  Stage 1 (dictionary-driven). Whisper writes Tharu with Nepali-ish spelling, so a correctly-heard
    word often lands one or two diacritics away from its NFDIN dictionary form. Stage 1 only changes
    a word when a small, principled perturbation of it lands on a REAL dictionary word. It does this
    with a "skeleton" index: every dictionary headword is keyed by collapsing well-known Devanagari
    confusion classes (short/long vowels, sibilants, dental/retroflex pairs, ब/व ...). An
    out-of-vocabulary token is looked up by its own skeleton:
      - exactly one dictionary word shares the skeleton -> high-confidence suggestion
      - several share it                                -> ambiguous, candidates listed for the human
      - none                                            -> unresolved, human must listen
    Because every suggestion is an actual dictionary entry, Stage 1 cannot invent a non-word.

  Stage 2 (observed-pattern repair). Fixes artifacts seen in these specific Whisper drafts that the
    existing cleanup_drafts.py structurally cannot catch, most importantly INTRA-token repeated
    syllables: cleanup_drafts splits on whitespace, so "अच्छाइज्वार्वार्वार्..." is a single token to
    it and slips past word/phrase repeat detection. Also flags rows where Whisper switched to English
    or emitted digit-run hallucinations, which need re-transcription rather than correction.

`reviewed` is NEVER set by this tool. It stays 0 so nothing enters training or test until a human
verifies it against the audio (CLAUDE.md's hard rule). The point is to turn the human pass from
"type everything" into "accept, reject, or listen" — the unresolved rows are named explicitly.

Usage:
  python -m data_acquisition.auto_correct --input data/drafts/X_drafts_cleaned.csv \
      --lexicon data_acquisition/dictionary/out/lexicon.tsv
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

DEV = r"ऀ-ॿ"
DEV_RE = re.compile(f"[{DEV}]")
LATIN_RE = re.compile(r"[A-Za-z]")
TOKEN_SPLIT = re.compile(r"(\s+)")          # keep whitespace so we can rebuild the line
STRIP_EDGE = re.compile(f"^[^{DEV}A-Za-z0-9]+|[^{DEV}A-Za-z0-9]+$")

# ---------------------------------------------------------------------------
# Stage 1 — dictionary skeleton index
# ---------------------------------------------------------------------------

# Characters Whisper routinely confuses when writing Tharu with Nepali orthography. Each group is
# collapsed to its first member when building a skeleton key, so words differing only within a group
# collide and can be matched against the dictionary.
# NOTE on what is deliberately NOT in this list. य/ज (ya/ja) were tried and removed: they are
# genuinely distinct phonemes, and merging them produced semantically catastrophic matches
# (जोन "which/who" -> यौन, an unrelated word). Nasalisation (ं ँ) is likewise NOT dropped — dropping
# it produced malformed candidates with the anusvara relocated (जों -> ंयो). Only the confusions
# Whisper actually makes when writing Tharu in Nepali orthography are collapsed.
CONFUSION_GROUPS = [
    "िी",              # i / ii   (ि ी)
    "ुू",              # u / uu   (ु ू)
    "ेै",              # e / ai   (े ै)
    "ोौ",              # o / au   (ो ौ)
    "सशष",        # s / sh / ss
    "नण",              # n / nn
    "तट",              # t / tt
    "थठ",              # th / tth
    "दड",              # d / dd
    "धढ",              # dh / ddh
    "बव",              # b / v
    "लळ",              # l / ll
    "इई",              # i / ii  (independent)
    "उऊ",              # u / uu  (independent)
    "ओऔ",              # o / au  (independent)
]
_CANON: Dict[str, str] = {}
for _g in CONFUSION_GROUPS:
    for _c in _g:
        _CANON[_c] = _g[0]

# Only truly free-varying marks are dropped: nukta and the zero-width joiners. Nasalisation is
# significant and is preserved (see note above).
_DROP = {"़", "‌", "‍"}


def skeleton(word: str) -> str:
    """Collapse a Devanagari word to a confusion-insensitive key."""
    out = []
    for ch in word:
        if ch in _DROP:
            continue
        out.append(_CANON.get(ch, ch))
    return "".join(out)


def build_skeleton_index(lexicon_tsv: str | Path) -> Tuple[Set[str], Dict[str, Set[str]]]:
    """Return (tharu_headwords, skeleton -> headwords sharing it).

    Headwords ONLY — deliberately excluding the Nepali gloss column. Matching Tharu against Nepali
    gloss text produced candidates that were not Tharu words at all (आंप, ंयो, सि all came from
    glosses, not headwords).
    """
    from data_acquisition.dictionary.oov import load_known_vocab

    vocab = {w for w in load_known_vocab(lexicon_tsv, include_nepali=False) if DEV_RE.search(w)}
    index: Dict[str, Set[str]] = defaultdict(set)
    for w in vocab:
        index[skeleton(w)].add(w)
    return vocab, index


def load_gloss_map(lexicon_tsv: str | Path) -> Dict[str, Tuple[str, str]]:
    """headword -> (nepali_gloss, english_gloss), first sense only.

    Used to give the reviewer a semantic scaffold: for the words we ARE confident about, show what
    they mean, so the meaning of the sentence constrains what the garbled words can be. This is a
    dictionary lookup, not a translation — nothing is generated.
    """
    out: Dict[str, Tuple[str, str]] = {}
    with Path(lexicon_tsv).open("r", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            hw = (row.get("headword") or "").strip()
            if not hw or hw in out:
                continue
            ne = (row.get("nepali_gloss") or "").split(",")[0].strip()
            en = (row.get("english_gloss") or "").split(",")[0].strip()
            out[hw] = (ne, en)
    return out


def suggest_token(
    tok: str, vocab: Set[str], index: Dict[str, Set[str]]
) -> Tuple[List[str], str]:
    """Return (candidate_dictionary_forms, status) for one bare token. NEVER rewrites.

    status: 'in_vocab' | 'suggest' | 'ambiguous' | 'unresolved' | 'skip'

    Suggestions are proposals for the human, not corrections to apply. Where the draft form and a
    dictionary form differ only by vowel length or a sibilant, BOTH are frequently real Tharu words
    (दूर/दुर, रूप/रुप, तू/तु all exist as headwords), so choosing between them requires hearing the
    audio. Applying such a change automatically would silently corrupt ground truth in either
    direction.
    """
    if not tok or not DEV_RE.search(tok):
        return [], "skip"
    if tok in vocab:
        return [], "in_vocab"
    cands = sorted(c for c in index.get(skeleton(tok), set()) if c != tok)
    if len(cands) == 1:
        return cands, "suggest"
    if len(cands) > 1:
        return cands[:4], "ambiguous"
    return [], "unresolved"


# ---------------------------------------------------------------------------
# Stage 2 — observed-pattern repair
# ---------------------------------------------------------------------------

# A 2-4 char unit repeated 3+ times, or a single char repeated 4+ times, anywhere inside a token.
# Non-greedy unit so the shortest true period is found; the backreference guarantees exact repeats.
_MULTI_CHAR_REPEAT = re.compile(r"(.{2,4}?)\1{2,}")
_SINGLE_CHAR_REPEAT = re.compile(r"(.)\1{3,}")


def collapse_intra_token_repeats(tok: str) -> Tuple[str, bool]:
    """Collapse a syllable repeated inside a single token, keeping one copy.

    This is the gap cleanup_drafts.py structurally cannot close: it splits on whitespace, so
    "अच्छाइज्वार्वार्वार्वार्" is a SINGLE token to it and slips past word/phrase repeat detection
    entirely. Here the repeat is found within the token regardless of where it starts.
    """
    if len(tok) < 6:
        return tok, False
    original = tok
    tok = _MULTI_CHAR_REPEAT.sub(r"\1", tok)
    tok = _SINGLE_CHAR_REPEAT.sub(r"\1", tok)
    return tok, tok != original


DIGIT_RUN_RE = re.compile(r"(?:\d[\d,\.]{6,})")


def stage2_flags(text: str) -> List[str]:
    """Classify rows that need re-transcription rather than correction."""
    flags = []
    if not text.strip():
        return ["empty"]
    latin = len(LATIN_RE.findall(text))
    dev = len(DEV_RE.findall(text))
    if latin > 0 and latin >= dev:
        flags.append("english_hallucination")   # Whisper switched language entirely
    if DIGIT_RUN_RE.search(text):
        flags.append("digit_run_hallucination")
    return flags


# ---------------------------------------------------------------------------
# Row processing
# ---------------------------------------------------------------------------

def process_row(
    row: Dict[str, str],
    vocab: Set[str],
    index: Dict[str, Set[str]],
    glosses: Optional[Dict[str, Tuple[str, str]]] = None,
) -> Dict[str, str]:
    src = (row.get("text_cleaned") or row.get("text") or "").strip()

    # --- Stage 2 first: repair mechanical artifacts before dictionary matching ---
    s2_flags = stage2_flags(src)
    parts = TOKEN_SPLIT.split(src)
    intra_fixed = 0
    for i, p in enumerate(parts):
        if p.strip() and DEV_RE.search(p):
            new, changed = collapse_intra_token_repeats(p)
            if changed:
                parts[i] = new
                intra_fixed += 1
    stage2_text = "".join(parts)
    stage2_text = re.sub(r"\s+", " ", stage2_text).strip()

    # --- Stage 1: dictionary-anchored SUGGESTIONS (text is not rewritten) ---
    suggestions: List[str] = []
    ambiguous: List[str] = []
    unresolved: List[str] = []
    for p in stage2_text.split():
        bare = STRIP_EDGE.sub("", p)
        if not bare:
            continue
        cands, status = suggest_token(bare, vocab, index)
        if status == "suggest":
            suggestions.append(f"{bare}->{cands[0]}")
        elif status == "ambiguous":
            ambiguous.append(f"{bare}->{'|'.join(cands)}")
        elif status == "unresolved":
            unresolved.append(bare)
    final = stage2_text

    # --- Stage 3 routing: tell the human exactly why a row needs them ---
    # Bands are set from the MEASURED distribution on this data (p10=0.45, p50=0.67, p75=0.86),
    # not from an absolute guess. Baseline OOV on Tharu drafts is ~0.7 (see cleanup_drafts.py's
    # note), so an absolute 0.5 cutoff would dump ~85% of rows into one bucket and give the
    # reviewer no useful ordering at all.
    n_dev_tokens = sum(1 for t in final.split() if DEV_RE.search(t))
    unresolved_rate = len(unresolved) / n_dev_tokens if n_dev_tokens else 1.0
    if s2_flags:
        need, prio = "+".join(s2_flags), 4          # re-transcribe, not correctable
    elif unresolved_rate >= 0.86:                   # worst quartile
        need, prio = "listen_required", 3
    elif unresolved_rate >= 0.67:                   # above median
        need, prio = "listen_recommended", 2
    elif ambiguous:
        need, prio = "pick_candidate", 1
    else:                                           # best ~quartile: mostly resolved
        need, prio = "spot_check", 0

    # --- Semantic scaffold: what the CONFIDENT words mean, for context-based resolution ---
    # Only in-dictionary tokens are glossed. This gives the reviewer the gist of the utterance so the
    # meaning constrains what the unresolved words can be. No translation is generated.
    ctx_en: List[str] = []
    ctx_ne: List[str] = []
    if glosses:
        for p in final.split():
            bare = STRIP_EDGE.sub("", p)
            g = glosses.get(bare)
            if g:
                ne, en = g
                if en:
                    ctx_en.append(f"{bare}={en}")
                if ne:
                    ctx_ne.append(f"{bare}={ne}")
    row["context_en"] = "; ".join(ctx_en)
    row["context_ne"] = "; ".join(ctx_ne)
    row["context_coverage"] = (
        round(len(ctx_en) / max(1, len([t for t in final.split() if DEV_RE.search(t)])), 2)
    )

    row["text_auto"] = final                 # stage-2 mechanical repairs ONLY (safe)
    row["dict_suggestions"] = "; ".join(suggestions)     # accept/reject these
    row["n_suggestions"] = len(suggestions)
    row["dict_ambiguous"] = "; ".join(ambiguous)         # pick one candidate
    row["auto_unresolved"] = " ".join(unresolved)        # no dictionary match — listen
    row["auto_intra_token_fixed"] = intra_fixed
    row["auto_unresolved_rate"] = round(unresolved_rate, 2)
    row["needs_human"] = need
    row["human_priority"] = prio
    row["reviewed"] = row.get("reviewed", "0") or "0"   # never auto-approve
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Two-stage auto-correction before human review.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--lexicon", default="data_acquisition/dictionary/out/lexicon.tsv")
    ap.add_argument("--out", default=None, help="default: <input>_autocorrected.csv")
    args = ap.parse_args()

    inp = Path(args.input)
    vocab, index = build_skeleton_index(args.lexicon)
    glosses = load_gloss_map(args.lexicon)
    print(f"Lexicon: {len(vocab)} Tharu headwords, {len(index)} distinct skeletons")

    with inp.open("r", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"No rows in {inp}")

    rows = [process_row(r, vocab, index, glosses) for r in rows]

    # Report
    n_sugg = sum(int(r["n_suggestions"]) for r in rows)
    n_amb = sum(1 for r in rows if r["dict_ambiguous"])
    intra = sum(int(r["auto_intra_token_fixed"]) for r in rows)
    need = Counter(r["needs_human"] for r in rows)
    print(f"\nRows: {len(rows)}")
    print(f"Stage 2 intra-token repeats collapsed (APPLIED) : {intra}")
    print(f"Stage 1 dictionary suggestions (NOT applied)    : {n_sugg}")
    print(f"Rows with ambiguous candidates to pick from     : {n_amb}")
    print("\nHuman workload routing:")
    for k, v in sorted(need.items(), key=lambda kv: -kv[1]):
        print(f"  {k:28s} {v:4d}  ({100*v/len(rows):.0f}%)")

    fields = list(rows[0].keys())
    out = Path(args.out) if args.out else inp.with_name(inp.stem + "_autocorrected.csv")
    # Sort easiest-first so the reviewer builds momentum
    rows.sort(key=lambda r: (int(r["human_priority"]), -int(r["n_suggestions"])))
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {out}")
    print("reviewed is still 0 on every row — only you set it after checking against the audio.")


if __name__ == "__main__":
    main()
