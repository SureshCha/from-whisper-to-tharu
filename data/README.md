# Corpus layout

Nothing in `data/` except these READMEs is committed (see `.gitignore`): audio and any
personally identifying material stay local, per the consent terms in the thesis appendices.

## Speech corpus

```
data/
  raw/
    broadcast/      *.wav|*.mp3|*.m4a   # §3.2 source category 1
    youtube/        ...                 # category 2 (community YouTube)
    archive/        ...                 # category 3 (linguistic archives)
    volunteer/      ...                 # category 4 (volunteer recordings, Appendix B protocol)
    cultural_event/ ...                 # category 5 (ceremonial / cultural-event archives)
  metadata.csv
  processed/        # written by Stage 1-4, incl. processed/segments/<uid>.wav (git-ignored)
  manifests/        # train.jsonl / val.jsonl / test.jsonl (written by Stage 5)
```

### `metadata.csv` columns

| column        | required | notes |
|---------------|----------|-------|
| utterance_id  | yes      | unique id |
| audio_path    | yes      | path to **this row's own** audio file (see "One row = one file" below) |
| text          | yes      | **human-verified** Tharu transcript (Devanagari) |
| speaker_id    | yes      | drives the speaker-independent split — never share a speaker across splits |
| dialect       | yes      | `chitwan` \| `dangaura` \| `kathariya` |
| source_type   | yes      | `broadcast` \| `youtube` \| `archive` \| `volunteer` \| `cultural_event` |
| duration_s    | rec.     | used for duration-balanced splitting and corpus hours |
| nepali_text   | optional | parallel Nepali sentence translation, when available (feeds the MT corpus) |
| reviewed      | yes      | `1` only after a bilingual reviewer has corrected the bootstrap draft (§4.2 Stage 4) |
| start_s       | optional | offset of this utterance within its original source recording, for provenance |
| end_s         | optional | (both written automatically by `data_acquisition/cut_segments.py`) |

Rows with `reviewed != 1` are ignored by the split — the zero-shot Whisper draft is never used as
ground truth.

### One row = one file (important — this is enforced, not just a convention)

`audio_path` must point to a file containing **only that row's utterance**. The loader has no
start/end offset to slice with — it reads the whole file named by `audio_path`. If you paste in
rows whose `audio_path` is a long shared recording (e.g. straight from a transcription worksheet
before cutting), `src/data_prep/run_all.py` will detect that the path is shared by more than one
row and **exclude all of those rows** from the manifests, printing a warning rather than silently
training on misaligned audio. Fix it with:

```
python -m data_acquisition.cut_segments \
    --worksheet <the timestamped worksheet CSV, with utterance_id,start_s,end_s> \
    --source-audio <the original shared recording> \
    --metadata data/metadata.csv \
    --out-dir data/processed/segments
```

This physically cuts each segment into its own 16 kHz mono WAV (via `soundfile` + `scipy`, no
ffmpeg needed) and rewrites `audio_path`/`start_s`/`end_s` for the rows it could match, leaving any
row it couldn't match (no recoverable timestamp) untouched so you can decide what to do with it
rather than have it silently mis-trained on. It backs up `metadata.csv` before writing
(`metadata.pre-cut.csv`).

## Parallel MT corpus

```
data/parallel/tharu_nepali.tsv     # Tharu -> Nepali pairs   (columns: tharu <TAB> target [<TAB> split])
data/parallel/tharu_english.tsv    # Tharu -> English pairs  (same format)
```
**Both files are always written Tharu-first on disk** (`tharu<TAB>other[<TAB>split]`). Which side
the model reads is decided by each config's `direction` field, not by a second copy of the data —
`src/mt/corpus.py` swaps the columns when Tharu is the generation target. So one TSV serves two
directions:

| Config | `direction` | Reads | Model input → output |
|---|---|---|---|
| `mbart50.yaml` | `tharu_to_nepali` | `tharu_nepali.tsv` | Tharu → Nepali — **thesis-evaluated (H2)** |
| `mbart50_en.yaml` | `tharu_to_english` | `tharu_english.tsv` | Tharu → English |
| `mbart50_ne2th.yaml` | `nepali_to_tharu` | `tharu_nepali.tsv` | Nepali → Tharu |
| `mbart50_en2th.yaml` | `english_to_tharu` | `tharu_english.tsv` | English → Tharu |

If the optional `split` column is omitted, a deterministic hash split is applied — **keyed on the
Tharu side in every direction**, so the same pair always lands in the same split and can never be in
forward-test and reverse-train simultaneously. Only `results/metrics/mt_mbart50.json`
(Tharu→Nepali) is read by `src/eval/aggregate.py` for the thesis tables.

⚠️ The two Tharu-*generating* directions contradict thesis §4.4.1 as currently written (which argues
Tharu should never be a generation target). That section and its downstream Ch5/Ch6 claims need
rewriting before a Tharu-generating model ships with a submission build — see `CLAUDE.md`.

Build/refresh both files at once with:
```
python -m data_acquisition.build_mt_corpus
```
It combines NFDIN dictionary pairs (word-level) with any sentence-level pairs found in
`metadata.csv` (rows with both `text` and `nepali_text` filled) and reviewed rows from
`data/parallel/chapter_pairs_review.csv`. As of 2026-08-16 the corpus has 216 real sentence-level
pairs this way (148 from the Chapter.pdf comparative-thesis extraction, 68 from human-translated
test-split Nepali text) out of 6,533 total — the rest remain dictionary word-level pairs.

## Human evaluation

```
data/human_eval/adequacy_ratings.csv   # columns: utterance_id, rater_id, adequacy_1to5
```
Filled in by native bilingual evaluators. Feeds Table 5.3 and hypothesis H3. These ratings are the
only source of the adequacy numbers — the code never generates them.
