# NFDIN Tharu–Nepali–English Dictionary — extraction

Source: **Chaudhari, B., Chaudhari, B., Chaudhari, S. and Chaudhari, N. (2023) Tharu–Nepali–English
Dictionary. Lalitpur: NFDIN (Adivasi Janajati Utthan Rastriya Pratisthan). ISBN 978-9937-9556-1-4.**
432 pages, ~10,500 entries. Body text is Unicode Devanagari; entries follow:

```
<Tharu headword> /<IPA>/ <ne-POS> <Nepali gloss> <en-POS> <English gloss>
अनुरोध /ʌnurodʰ/ ना. अनुरोध, आग्रि n. request, appeal
```

## Run
```
python -m data_acquisition.dictionary.extract_dictionary \
    --pdf "../Tharu Dictionary Final_kbieavz.pdf" --out data_acquisition/dictionary/out
```

## Outputs (in `out/`, git-ignored)
| File | Rows | Use |
|------|------|-----|
| `lexicon.tsv` | ~10,500 | full trilingual lexicon: headword, IPA, POS, Nepali gloss, English gloss, book page |
| `tharu_nepali_pairs.tsv` | ~10,500 | **lexical** Tharu→Nepali pairs — augments the MT corpus (§4.4) and gives vocabulary coverage |
| `pronunciation_lexicon.tsv` | ~10,500 | Tharu→IPA — G2P / lexicon aid and pronunciation reference for ASR |
| `NOTICE.txt` | — | copyright + usage notice |

## How it helps the project
- **MT (§4.4):** the thesis already lists dictionaries as an MT-corpus source. These are *word-level*
  pairs (not sentences), so use them to **augment** sentence-level pairs and broaden rare-word
  coverage — not as a substitute for sentential parallel data. As of 2026-08-16 there are **216**
  real sentence-level Tharu-Nepali pairs (148 from the Chapter.pdf extraction, 68 from
  human-translated test-split Nepali text) out of 6,533 total pairs — the rest remain dictionary
  word-level. Build/refresh the combined corpus with `python -m data_acquisition.build_mt_corpus`
  (see `data/README.md`).
- **ASR:** the IPA pronunciation lexicon supports grapheme-to-phoneme work, lexicon-constrained
  decoding, and a sanity reference for transcription review.
- **Orthography:** an authoritative spelling/normalisation reference for Tharu Devanagari, useful when
  bilingual reviewers correct bootstrap transcripts (§4.2 Stage 4).
- **Citation:** a real, authoritative source (NFDIN, government-published) — cite in §3.2/§4.4.

## ⚠️ Copyright / use
The dictionary's own notice permits **review and research citation/quotation** but **not wholesale
reproduction without NFDIN's permission**. Therefore:
- Use the extracts for **model training and thesis citation** only.
- **Do NOT** redistribute the extracted lexicon/pairs as part of the open CC-BY-SA corpus without
  **written permission from NFDIN** (mail@nfdin.gov.np). The `out/` folder is git-ignored for this reason.
- If you want the lexicon in the public release, request NFDIN permission first (a short email; happy to draft).

## Known limitations
- ~1–2% of multi-line entries merge the English gloss into the Nepali column; ~102 entries (~1%) have
  no English gloss. Single-line entries (the large majority) parse cleanly. Refine
  `extract_dictionary.py`'s continuation handling if you need a publication-grade lexicon.
- Front matter (preface, pages ~3–8) is in a legacy Preeti-style font and is intentionally skipped.
