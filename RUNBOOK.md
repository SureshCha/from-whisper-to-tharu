# RUNBOOK — from collected audio to thesis results

The authoritative, sequential guide. Steps marked **[GPU]** run on Colab/Kaggle (see the three
notebooks in the repo root — `tharu_pipeline_colab.ipynb`, `tharu_training_colab.ipynb`,
`tharu_training_kaggle.ipynb`); **[human]** steps only you or your evaluators can do; everything
else runs locally, no GPU needed. Integrity rule throughout: thesis placeholders are filled only
with numbers this pipeline actually measures — nothing is hand-invented. See `CLAUDE.md` for the
hard rules and current corpus status; this file is the "what do I run, in what order" guide.

**Scope is settled, not open:** this is a pilot study (currently ~0.23h usable, targeting 1–3h).
See `MASTER_PLAN.md` for the day-by-day schedule. Report the actual size honestly in the thesis —
don't wait for "enough" data before writing it up.

---

## Step 0 — One-time environment
- **Local (this machine):** no GPU needed for anything except training. Needs `soundfile`, `scipy`,
  `numpy` at minimum (for `cut_segments.py`, `audio_qc.py`, manifest building). No `ffmpeg` required
  for the local steps — segment cutting uses `soundfile` + `scipy.signal.resample_poly` directly.
- **GPU (Colab or Kaggle):** Python 3.10–3.11 (not 3.14 — PyTorch wheels are unreliable there).
  `pip install -r requirements.txt` and `apt-get install -y ffmpeg` (only needed there for the
  Stage-1-4 drafting notebook, not for training/eval). Upload/clone the `tharu-pipeline/` folder so
  the `src/` package is importable.

## Step 1 — Organise the audio + log rights
- Drop files into `audio/` (working area) or `data/raw/<source>/` where `<source>` ∈
  broadcast | youtube | archive | volunteer | cultural_event.
- For anything from the internet, add a row per item to `data_acquisition/sources.csv` with a
  **verified licence** (the downloader/record-keeping refuses blank licences). Copyrighted clips
  are *training-only* and must NOT enter the open release.
- **Triage quality:** `python -m data_acquisition.audio_qc --dir data/raw` (or point at `audio/`)
  → read `qc_report.tsv`; drop `reject` rows (songs, silent, clipped). **Songs are rejected — use
  spoken audio only.**

## Step 2 — Prepare + draft transcripts [GPU — `tharu_pipeline_colab.ipynb`]
- Upload raw audio; the notebook runs Stages 1–4: 16 kHz mono normalisation, loudness + denoise,
  Silero VAD segmentation (<30 s clips), and a zero-shot Whisper-medium **draft** transcript per
  segment. Produces a segments worksheet per source file (`utterance_id, source_file, start_s,
  end_s, text` draft + others).
- Run `python -m data_acquisition.cleanup_drafts` on the drafts to flag hallucinations (repeated
  words, garbage) and out-of-dictionary words, so review can start with the cleanest rows.
- **Keep the worksheet CSVs** (with `start_s`/`end_s`) — you need them for Step 3b below, even
  after transcripts are corrected and merged into `metadata.csv`.

## Step 3 — Transcribe **[human — the real bottleneck]**
### 3a. Correct the drafts
- A **bilingual reviewer** (native Tharu speaker) corrects each draft — the Whisper draft is
  **never** ground truth. Fix spelling to the NFDIN-dictionary orthography, fill `speaker_id`
  (unique per distinct voice) and `dialect` (chitwan/dangaura/kathariya), and set `reviewed=1`.
  Optionally fill `nepali_text` — this is currently **empty on every row** in the corpus, and it's
  the only way real *sentence-level* Tharu→Nepali pairs get created (see Step 4).
- Fold corrected rows into `data/metadata.csv` (see `data/README.md` for the full column list,
  including `start_s`/`end_s`).

### 3b. Cut real per-utterance audio (required — see "one row = one file")
`metadata.csv`'s `audio_path` must point to a file containing **only that row's utterance** — the
loader reads the whole file named there, with no slicing. If your worksheet still has many rows
sharing one long source recording, cut real per-utterance clips before building splits:
```
python -m data_acquisition.cut_segments \
    --worksheet <the timestamped worksheet CSV> --source-audio <the shared source recording> \
    --metadata data/metadata.csv --out-dir data/processed/segments
```
This writes one 16 kHz mono WAV per matched row into `data/processed/segments/`, rewrites
`audio_path`/`start_s`/`end_s`/`duration_s` for those rows, and backs up the previous
`metadata.csv` first. **Rows it can't match (no recoverable timestamp) are left untouched and
reported — decide what to do with them (re-segment the source, or exclude) rather than guess.**
If you skip this step, `src/data_prep/run_all.py` (Step 5) will detect and automatically exclude
any row whose `audio_path` is shared by more than one row, printing a warning — it will not
silently train on misaligned audio, but the excluded utterances then don't count toward your
corpus at all.

## Step 4 — Build the parallel MT corpus
```
python -m data_acquisition.build_mt_corpus
```
Combines NFDIN dictionary pairs (word-level, both directions) with any sentence-level pairs found
in `metadata.csv` (rows with both `text` and `nepali_text` filled), deduplicates, and writes:
- `data/parallel/tharu_nepali.tsv` — **Tharu→Nepali** (the thesis-evaluated direction, H2)
- `data/parallel/tharu_english.tsv` — **Tharu→English** (additional, working, not thesis-reported
  by default — `src/eval/aggregate.py` doesn't read it unless you decide to add that)

If you haven't run the NFDIN extraction yet: `python -m data_acquisition.dictionary.extract_dictionary
--pdf "../Tharu Dictionary Final_kbieavz.pdf" --out data_acquisition/dictionary/out` first.

### Reverse directions (Nepali/English→Tharu) — code DONE, thesis rewrite DONE (2026-07-27)
All four directions now work off the same two TSVs; orientation comes from each config's
`direction` field (`<source>_to_<target>`, validated at load time):

| Config | Direction | Tags | Notes |
|---|---|---|---|
| `mbart50.yaml` | `tharu_to_nepali` | ne_NP→ne_NP | **thesis-evaluated (H2, Table 5.2)** |
| `mbart50_en.yaml` | `tharu_to_english` | ne_NP→en_XX | working, not thesis-reported |
| `mbart50_ne2th.yaml` | `nepali_to_tharu` | ne_NP→ne_NP | generates Tharu; weakest (same tag both sides) |
| `mbart50_en2th.yaml` | `english_to_tharu` | en_XX→ne_NP | generates Tharu; better pivot (tags differ) |

The train/val/test split is keyed on the **Tharu** side in every direction, so a pair can never be
in forward-test and reverse-train at once (verified: forward and reverse give identical split
counts). Only `results/metrics/mt_mbart50.json` is read by `src/eval/aggregate.py`.

> §4.4.1 was rewritten on 2026-07-27 to match the code: the design reversal is documented honestly
> (the original harm-vector objection is kept, not deleted, and stated as "not dissolved"), with
> four implemented mitigations (reviewed=1 gate, confidence-score warning, Tharu→Nepali remains the
> only H2-evaluated direction, separate artefacts for independent retirement). Ch5's risk table and
> Ch6's normative example were updated to match. See `CLAUDE.md` for the full list of touched
> sections. This is resolved — no outstanding blocker before shipping a Tharu-generating model.

## Step 5 — Speaker-independent split + sanity check
```
python -m src.data_prep.run_all --config configs/data.yaml
```
Writes `data/manifests/{train,val,test}.jsonl` and prints a **corpus summary** (hours, by-dialect,
by-source, speaker count). Read the warning block if any rows get excluded (Step 3b). As of
2026-08-16 the safely-usable corpus is **251 utterances, 0.305h, 4 speakers — 204 Kathariya + 47
Dangaura** (zero Chitwan collected yet; the test split is 100% Kathariya, all Dangaura in train, so
no cross-dialect comparison is possible) — state the real numbers in the thesis, don't wait for a
target size. Two parallel manifest sets now exist for the TTS-augmentation ablation:
`data/manifests_realonly/` (control, this same 251) and `data/manifests_augmented/` (treatment,
+180 filtered TTS-synthesised training utterances, val/test identical to control) — see
`configs/data_realonly.yaml` / `configs/data_augmented.yaml`.

## Step 6 — (recommended) De-risk transfer on Nepali first [GPU]
```
python -m data_acquisition.fetch_open_data --corpus slr43   # CC-BY-SA Nepali, small
```
Optionally intermediate-fine-tune Whisper on this before the Tharu fine-tune — a standard
low-resource transfer step, and a cheap way to sanity-check the training code before spending GPU
time on the real (much smaller) Tharu run.

## Step 7 — Upload data + train the models [GPU — `tharu_training_colab.ipynb` or `tharu_training_kaggle.ipynb`]
- **Upload a zip that preserves the `data/...` folder structure** (e.g. `zip -r data.zip data/`
  including `data/manifests/`, `data/metadata.csv`, and `data/processed/segments/`) — the notebooks
  now just extract it and verify every `audio_path` the manifests need is present; they no longer
  try to guess/re-derive filenames, since the real per-utterance files already exist locally from
  Step 3b.
- Training configs are **pilot-scaled**, not the thesis's full-corpus §4.3.2/§4.4.2 numbers — check
  each config's header comment for what it currently mirrors:
```
python -m src.asr.train_whisper --config configs/whisper_small.yaml
python -m src.asr.train_mms      --config configs/mms.yaml
python -m src.mt.train_mbart      --config configs/mbart50.yaml        # Tharu->Nepali (thesis, H2)
python -m src.mt.train_mbart      --config configs/mbart50_en.yaml     # Tharu->English
python -m src.mt.train_mbart      --config configs/mbart50_ne2th.yaml  # Nepali->Tharu  (see §4.4.1 warning)
python -m src.mt.train_mbart      --config configs/mbart50_en2th.yaml  # English->Tharu (see §4.4.1 warning)
```
Each config writes to its own `output_dir`/`metrics_out`, so directions never overwrite each other.
Train only the directions you need — the Tharu→Nepali one is the only one the thesis reports.

## Step 8 — Evaluate ASR + MT [GPU]
```
python -m src.asr.evaluate_asr --config configs/whisper_small.yaml --split test
python -m src.asr.evaluate_asr --config configs/mms.yaml           --split test
python -m src.mt.evaluate_mt   --config configs/mbart50.yaml       --split test
```
→ writes `results/metrics/*.json` with WER/CER/BLEU/chrF, **95% bootstrap CIs**, and per-dialect /
per-source breakdowns. (With the corpus currently 100% Kathariya, the by-dialect breakdown will
only have one row — expected and worth stating plainly, not hidden.)

## Step 9 — Human adequacy evaluation (H3) **[human]**
- `python -m src.pipeline.run_pipeline --config configs/pipeline.yaml --split test` → produces the
  Nepali outputs.
- **Two native Tharu–Nepali bilingual evaluators** rate each output per the rubric in **Appendix
  C** (strict = both rate >3.0, primary; relaxed = either, sensitivity check) →
  `data/human_eval/adequacy_ratings.csv`.
- Re-run `run_pipeline` (it ingests the ratings) → `results/metrics/pipeline.json` (incl. Cohen's
  kappa, H3 %, Wilson CI on the proportion).

## Step 10 — Aggregate into thesis artefacts
```
python -m src.eval.aggregate
```
→ `results/tables/table_5_1..5_4.csv` and `results/figures/figure_5_1_dialect_wer.png` — the
**only** legitimate source of the thesis numbers. Any "NOT YET MEASURED" cell means that
experiment hasn't run yet.

## Step 11 — Put the real numbers in the thesis
- Send the `results/` folder (CSVs + metrics JSON). Fills every `[insert]` placeholder, writes the
  Chapter 6 hypothesis verdicts against the measured values, embeds the real Figure 5.1, reconciles
  every narrative number (e.g. "X% WER reduction"), and re-runs the integrity check. *(Or fill them
  yourself from the CSVs — they map 1:1 to the tables.)*
- **If a reverse-direction model was built and shipped by this point**, §4.4.1 and its downstream
  claims must be rewritten first (see Step 4's note) — don't let this slip to a final proofread.

## Step 12 — Final formatting **[you]**
- In Word: update the Table of Contents, complete the List of Tables / List of Abbreviations, set
  page numbers (Update Fields). Fill the ethics committee + reference + date, the reviewer's name,
  and the repository DOI placeholders.

## Step 13 — Release the artefacts
- Push code (Apache-2.0), trained models, corpus *partitions* (volunteer + open-licensed only), and
  eval scripts to a public repo; archive a versioned copy (e.g. Zenodo) for the DOI named in the
  "Data and Code Availability" statement. **Keep copyrighted/NFDIN-derived material out of the
  release** — this includes any `deployment/*/lexicon.tsv` (git-ignored on purpose; never force-add
  it). If deploying `deployment/huggingface-space/`, the dictionary layer stays disabled unless you
  have NFDIN's written permission and supply your own local `lexicon.tsv` (not committed).

---

### The short version
Collect spoken audio → QC (drop songs) → draft + review (**human**) → cut real per-utterance audio
→ build MT corpus → split & check size → train → evaluate → **human ratings (Appendix C)** →
aggregate → fill the thesis → format & release.

The two genuinely slow parts are **transcription** (Step 3a) and **adequacy rating** (Step 9) —
both need bilingual people, not compute. Everything else is a handful of commands. When
`results/` exists, that's the cue to finish the thesis.

### Known open items (tracked, not silently dropped)
1. Zero Chitwan data collected yet — the dialect-disaggregated comparison (§3.4.3) remains
   unanswerable until some is collected; the current test split is 100% Kathariya.
2. 216 of 6,533 MT pairs are real sentence-level (148 Chapter.pdf, 68 human-translated test text);
   the remaining 6,317 are still dictionary word-level, so H2's BLEU is a mix of lexical-lookup and
   sentence-translation signal, disclosed in the thesis (§5.1.2 / the H2 verdict draft).
3. Reverse-direction (Nepali/English→Tharu) translation: **code is built and tested** (four
   directions, split-contamination guard in place); §4.4.1's thesis rewrite is **done** (2026-07-27).
   These directions remain untrained/not thesis-reported by choice, not blocker.
4. `deployment/huggingface-space/` is a working local scaffold, never deployed/pushed, and is a
   **separate app** from the trained speech pipeline (dictionary+LLM text translator only — no ASR,
   doesn't import `TharuPipeline`). Its own dictionary layer is intentionally disabled (NFDIN
   copyright) until permission is obtained. Wiring the real Whisper/mBART pipeline into it would be
   a distinct build-out (add `transformers`/`torch`, decide how a public Space would obtain the
   checkpoints), not something Step 13 does automatically.
5. mBART Tharu→Nepali (H2) training is in progress on Kaggle as of 2026-08-16; the local `checkpoints/`
   and `results/metrics/*.json` files this step needs don't exist yet until that run is downloaded.
6. Human adequacy ratings (H3) are complete (68/68, both raters) but were collected against
   human-translated reference text, not the model's own output — re-collect against real
   `nepali_output` once Step 9's `run_pipeline` call runs against the finished checkpoints.
