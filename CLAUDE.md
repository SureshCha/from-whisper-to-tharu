# Tharu Pipeline — Claude Code Project Guide

## What this is

MSc thesis codebase: **"From Whisper to Tharu"** — the first end-to-end speech-to-text-translation
pipeline for the Tharu language (Nepal). Transfer learning from Whisper-small (ASR) and mBART-50 (MT).

**Thesis author:** Suresh Chaudhary (native Tharu speaker, MSc Computing & Data Science)
**Supervisor:** Manoj Shrestha

## Critical rules

- **NEVER hand-enter thesis numbers.** Every metric comes from `src/eval/aggregate.py` reading `results/metrics/*.json`. No exceptions.
- **NEVER use unreviewed transcripts.** Only rows with `reviewed=1` enter training/test. Whisper drafts are NOT ground truth.
- **Speaker-independent splits only.** No speaker_id may appear in more than one split. Enforced in code.
- **Rights-gated data.** The downloader refuses rows without a verified licence. Copyrighted material is training-only, never in the open release.
- **NFDIN dictionary extracts stay out of public release surfaces.** Research/citation use only (no redistribution without NFDIN's permission) — this applies to `data_acquisition/dictionary/out/` AND any deployment folder (e.g. `deployment/*/lexicon.tsv`, git-ignored). Never `git add` a copy of it.
- **Do not describe this as production-ready.** The checked-in test results show very poor ASR and MT quality, and the pipeline has no human-rated outputs. Any real-world release requires new evidence and community-led validation.
- **Keep the default branch stable.** Work in a focused task branch, push it to `origin`, and merge through a reviewed pull request. Different disks/computers should clone the same GitHub repository and sync with `fetch`/`pull`; do not create a separate branch for each disk.
- **Community collection is closed by default.** The local intake binds to localhost and stores private files under git-ignored `data/community_submissions/`. The public package separates contributor and authenticated curator routes, but must not accept real material until approved consent wording, verified persistent storage, retention/deletion automation, and abuse controls are ready. Immediate publication additionally requires a separate contributor opt-in; source links are never fetched and submissions never enter training automatically.
- **Directionality was intentionally expanded, and the thesis now matches the code (RESOLVED
  2026-07-27).** §4.4.1 *originally* argued Tharu should never be a generation target (risk:
  non-Tharu-speakers could use synthetic Tharu output to skip learning Tharu), and Ch5's risk table
  + Ch6's normative example both cited that restriction as an ethical contribution. Suresh decided
  the project needs real, user-facing Nepali→Tharu and English→Tharu translation too (pivot-quality
  rationale: English/Nepali MT resources are far richer, and Nepali-Tharu are lexically close, so
  round-tripping through them improves quality). Both halves of that change are now complete:
  1. **Code — DONE (2026-07-27).** `src/mt/corpus.py` is now direction-aware: `Pair` holds
     direction-neutral `source`/`target` (plus `tharu` for provenance), `direction` is parsed and
     validated (`<source>_to_<target>`, exactly one side must be `tharu`, malformed values raise),
     and `load_pairs(..., reverse=)` swaps columns. Four configs: `mbart50.yaml` (tharu_to_nepali),
     `mbart50_en.yaml` (tharu_to_english), `mbart50_ne2th.yaml` (nepali_to_tharu),
     `mbart50_en2th.yaml` (english_to_tharu). **The split is keyed on the Tharu side in every
     direction**, so a pair can never be in forward-test and reverse-train at once (verified:
     identical split counts both ways; covered by `test_mt_direction` in the smoke test, now 8/8).
     Caveat baked into the configs: `nepali_to_tharu` has ne_NP on BOTH sides (Tharu has no mBART
     code) so it gets no language-tag signal — expect it to be the weakest direction;
     `english_to_tharu` (en_XX→ne_NP) is the better pivot into Tharu.
  2. **Thesis — DONE (2026-07-27).** §4.4.1 rewritten and saved into
     `Suresh_Chaudhary_10366257.docx` (backup: `...BACKUP-before-4.4.1-rewrite.docx`). 12 verified
     edits, framed as a *documented design reversal* (which fits the agile methodology of §3.1.2 and
     the fact the thesis already recorded dropping bidirectionality in Sprint 7). New heading
     "Translation Direction: A Design Decision Reversed"; body expanded 1→6 paragraphs keeping the
     original objection intact and stating honestly that it is "not dissolved"; four *implemented*
     mitigations (machine-generated Tharu never enters the corpus via the reviewed=1 gate;
     confidence score + warning; Tharu→Nepali remains the only H2-evaluated direction; separate
     artefacts so a community steward can retire the reverse models independently). Also updated:
     abstract, §2.3.4, §5.3.1, §6.2, §6.5, Table 5.4's risk row ("Bounded by implemented
     mitigations, not eliminated"), and §4.6's decision table (decision/rejected-alternative cells
     swapped). No stale contradicting claims remain.
  - **Tharu→Nepali remains the thesis-evaluated, hypothesis-tested direction** (H2, Table 5.2).
  - Tharu→English (`configs/mbart50_en.yaml`) is additionally wired and working (not experimental —
    it's a real, intentional direction), but like the reverse directions above, is not read by
    `aggregate.py`/reported in the thesis tables unless that's deliberately decided and documented.

## Architecture

```
tharu-pipeline/
├── configs/           # Hyperparameters (YAML, mirrors thesis exactly)
├── src/
│   ├── common/        # config, seeding, manifest, partition, confidence, metrics, stats
│   ├── data_prep/     # 5-stage audio pipeline + transcribe_worksheet
│   ├── asr/           # Whisper-small + MMS fine-tune & eval
│   ├── mt/            # mBART-50 fine-tune & eval (Tharu→Nepali)
│   ├── pipeline/      # End-to-end engine + confidence scoring
│   ├── demo/          # Gradio app
│   ├── eval/          # Tables 5.1-5.4 + Figure 5.1 (authoritative numbers)
│   └── figures/       # Conceptual diagrams (Figs 1.1, 1.2, 4.1)
├── data_acquisition/  # Rights-gated downloader, audio QC, cut_segments.py, build_mt_corpus.py,
│                      # volunteer app, dictionary extraction, cleanup_drafts
├── tests/             # Smoke test (no GPU needed)
├── data/              # Git-ignored: raw audio, metadata, manifests, parallel corpus, human eval
├── results/           # Metrics JSON, tables CSV, figures PNG
├── deployment/        # Public community intake package; collection remains closed by default
└── audio/             # Working audio files (outside pipeline, in parent dir)
```

Sequential run guide: `RUNBOOK.md`. Three Colab/Kaggle notebooks in the parent (`Data Science/`)
directory do the GPU steps: `tharu_pipeline_colab.ipynb` (Stages 1-4 drafting), `tharu_training_colab.ipynb`
and `tharu_training_kaggle.ipynb` (train → evaluate → aggregate, end to end).

## Real-world readiness assessment (reviewed 2026-12-19)

This repository is a substantial research prototype: it has data preparation, training, evaluation,
and a Gradio interface. It is not yet a dependable community translation product. The checked-in
evidence is the source of truth for the current model baseline; older status text below is historical
and must not override these artifacts:

- The test metrics cover 68 utterances, all reported as Kathariya and YouTube. They do not establish
  quality for other dialects, speakers, recording conditions, or everyday use.
- `results/metrics/asr_whisper_small_realonly.json` reports WER 97.9% and CER 75.9%.
  `results/metrics/asr_whisper_small_augmented.json` reports WER 142.2% and CER 141.8%.
- `results/metrics/mt_mbart50.json` reports BLEU 0.035 and chrF 6.18 on 403 pairs. The data README
  describes most MT pairs as dictionary/word-level, so these scores are not evidence of useful
  sentence translation.
- `results/metrics/pipeline.json` reports zero human-rated outputs. Do not treat its model confidence
  score as calibrated probability or evidence that users can safely rely on a translation.
- Project documents report a reviewed speech corpus of 251 utterances, about 0.305 hours, and four
  speakers. The raw corpus is excluded from this checkout, so verify current corpus statistics from
  the authorized local data before planning experiments.

### Priorities before a real-world pilot

1. Agree with Tharu speakers and relevant community partners on the intended users, task, dialects,
   consent, data rights, and what errors would be unacceptable. Do not assume one dialect or a single
   speech-to-translation workflow represents all users.
2. Expand and review consented, licensed, speaker-diverse Tharu speech and sentence-level parallel
   translations. Keep speakers and near-duplicate utterances isolated across train, validation, and
   test; report per-dialect and per-condition results.
3. Establish reproducible baselines and compare candidate ASR/MT approaches using held-out data.
   Keep model selection separate from final test evaluation; record dataset versions, config,
   checkpoint, decoding settings, and metrics for every run.
4. Evaluate transcription and translation separately, then test the complete task with bilingual
   human reviewers. Include error analysis, uncertainty calibration, and a clear abstain/review path;
   raw token probabilities are not calibrated confidence.
5. Before presenting the demo as usable, verify audio-file and microphone handling, audio duration
   limits, device placement, empty/failed inputs, and accessible warnings. The current Whisper path
   truncates audio at its 30-second feature window; do not silently imply longer recordings are
   processed in full.
6. Only after community review and measured quality improve should deployment, monitoring, privacy
   controls, rollback, and support be designed.

### Git and cross-device workflow

- Keep `main` as the reviewed, runnable baseline. Branch from the latest `main` for one coherent task:
  `feature/<issue>-<topic>`, `fix/<issue>-<topic>`, `experiment/<topic>`, or `docs/<topic>`.
- Commit code, tests, configs, and permitted documentation. Never commit raw audio, identifiable
  transcripts, restricted dictionary data, credentials, or model weights. Store large/restricted
  artifacts only in an explicitly authorized location and document how to obtain them.
- Include the experiment/config identity and reproducible evaluation outputs when changing model
  behavior. Do not overwrite or hand-edit metric JSON to make results look better.
- Push each working branch to GitHub and open a pull request into `main`. On another disk/computer,
  clone the repository or fetch and check out the same remote branch; commit/push before switching
  devices and pull before continuing. Git branches track source history, not copies of datasets or
  model files.

### Known implementation checks

- In `src/demo/app.py`, Gradio supplies an audio filepath (`type="filepath"`), while the inference
  engine appears to pass its input directly to the audio feature extractor as a waveform. Verify and
  fix this boundary before relying on uploaded or recorded audio; add a focused regression test.
- `TharuPipeline.transcribe` currently processes Whisper's fixed 30-second window. For longer audio,
  implement and test explicit chunking or reject it with a user-visible error rather than silently
  truncating.
- Confidence bands in `src/common/confidence.py` use model token scores and fixed cutoffs. Calibrate
  against a representative human-labelled validation set before interpreting these bands as
  probabilities or as release-quality assurance.

## Key commands

```bash
# Smoke test (no GPU, no data)
python -m tests.smoke_test

# Extract NFDIN dictionary
python -m data_acquisition.dictionary.extract_dictionary --pdf "../Tharu Dictionary Final_kbieavz.pdf" --out data_acquisition/dictionary/out

# Clean up Whisper drafts (flag hallucinations, OOV)
python -m data_acquisition.cleanup_drafts --input drafts.csv --lexicon data_acquisition/dictionary/out/lexicon.tsv

# Build speaker-independent splits
python -m src.data_prep.run_all --config configs/data.yaml

# Train ASR (GPU)
python -m src.asr.train_whisper --config configs/whisper_small.yaml
python -m src.asr.train_mms --config configs/mms.yaml

# Evaluate ASR
python -m src.asr.evaluate_asr --config configs/whisper_small.yaml --split test

# Train MT (GPU)
python -m src.mt.train_mbart --config configs/mbart50.yaml

# Evaluate MT
python -m src.mt.evaluate_mt --config configs/mbart50.yaml --split test

# End-to-end pipeline
python -m src.pipeline.run_pipeline --config configs/pipeline.yaml --split test

# Generate thesis tables + figures
python -m src.eval.aggregate
python -m src.figures.make_thesis_figures

# Demo
python -m src.demo.app
```

## Historical project snapshot (2026-08-16; superseded by checked-in metrics)

- **Reviewed corpus (safe to train on):** 251 utterances, 0.305h, 4 speakers — 204 Kathariya + 47
  Dangaura (the 3 short TikTok/snaptik clips were re-segmented and are back in). **Zero Chitwan data**
  collected yet — the dialect-disaggregated story remains open; the test split is 100% Kathariya
  (all 47 Dangaura utterances fall in train), so no cross-dialect WER comparison is possible yet.
- **TTS-augmentation ablation, two arms sharing identical val/test splits:**
  - `realonly` (control): train=115, val=68, test=68 (251 total) — `configs/data_realonly.yaml`,
    `configs/whisper_small_realonly.yaml`, `configs/pipeline.yaml`.
  - `augmented` (treatment): train=295, val=68, test=68 (431 total) — adds 180 filtered
    TTS-synthesised utterances to training only (see `data_acquisition/tts/`, `src/tts/`), never
    into val/test. `configs/data_augmented.yaml`, `configs/whisper_small_augmented.yaml`,
    `configs/pipeline_augmented.yaml`.
- **Parallel MT corpus:** 6,533 pairs total. 6,317 are still dictionary word-level (`nfdin_dictionary`
  provenance). **216 are now real sentence-level pairs**: 148 from the Chapter.pdf comparative-thesis
  extraction (Udaypure/Kochila Tharu — a different dialect from the speech corpus, pinned to `train`,
  disclosed in §3.2/§5.1.2, treated like the NFDIN extracts — cite, no open redistribution), and 68
  from human-translated Nepali text for the held-out test-split utterances (provenance
  `metadata_reviewed`, verified pinned to the `test` split with zero leak). Rebuild with
  `python -m data_acquisition.build_mt_corpus --manifest-dir data/manifests_realonly` (or
  `_augmented`) — this pins any pair matching a held-out utterance to that exact split rather than
  letting an independent hash decide, closing a leak class that recurred twice this project (TTS
  audio, then human Nepali translations).
- **Models — training in progress on Kaggle (kernel `beckgeo/tharu-training`), snapshotted per
  stage so partial progress survives a session-wall cutoff:**
  - **Whisper-small ASR (augmented arm): TRAINED + EVALUATED.** WER=175.1%, CER=132.6% on the
    speaker-independent test split — `results/metrics/asr_whisper_small_augmented.json`. Against the
    H1 threshold (<40%), this **rejects H1** on real evidence; validation WER never dropped below
    ~143% across checkpoints while validation loss plateaued after ~epoch 3 — consistent with
    overfitting a small training set, not a code defect (the ASR `pipeline()` `KeyError: 'num_frames'`
    bug that previously blocked evaluation entirely is fixed — `evaluate_asr.py` now drives
    `AutoModelForSpeechSeq2Seq`/`AutoProcessor` directly instead of `transformers.pipeline()`).
  - **mBART-50 Tharu→Nepali (H2): training**, not yet complete as of this writing.
  - **MMS adapter, end-to-end pipeline (H3 inputs), Tharu→English:** optional, queued after Whisper
    and mBART in the run order specifically so a session-wall cutoff only costs optional stages, not
    the two hypothesis-critical results.
  - Local `checkpoints/` do not exist yet — nothing has been downloaded from Kaggle to this machine.
- **Human adequacy ratings (H3):** both rating sheets are **68/68 rated** (`adequacy_suresh_c.csv`,
  `adequacy_gyani_maya_t.csv`) — collected against the *human-translated* Nepali reference text,
  since the pipeline hasn't produced real model output yet. Once `run_pipeline` runs against the
  finished checkpoints, regenerate the sheets with the model's actual `nepali_output`
  (`data_acquisition/make_rating_sheets.py`) and have both raters re-rate against that — rating the
  human reference doesn't test H3 as designed.
- **Thesis (`Suresh_Chaudhary_10366257.docx`):** all four previously-drafted sections are integrated
  (new §3.8 Project Management, §4.7 Technical Challenges, §6.5 Critical Evaluation, full Appendices
  A/B/C with a draft-note flag at §6.1 pending real verdicts). Chapter 6 renumbered 6.1–6.9
  consistently. Six conceptual diagrams are now actually embedded in the body (Figures 1.1, 1.2, 4.1
  were previously only List-of-Figures placeholders with no image ever pasted in — now fixed — plus
  three new diagrams: 2.1 the Aim→Objectives→RQs→Hypotheses logical chain, 3.1 the four-layer ethics
  framework, 3.2 speaker-independent vs random splitting). Figure 5.1 (dialect-disaggregated WER)
  remains a placeholder pending real numbers, correctly, since the test split has only one dialect.
- **Deployment:** `deployment/huggingface-space/` packages public contribution, withdrawal, published
  materials, and authenticated curator workflows. It is not deployed; collection is closed by
  default and real collection remains blocked on consent, durable private storage, retention, and
  abuse controls. The model demo (`src/demo/app.py`) is separate and loads `TharuPipeline` checkpoints.
- **Scope:** Pilot study (0.305h corpus, two dialects, 4 speakers). Pipeline is complete and now has
  its first real measured result; methodology remains the primary contribution given the corpus scale.
- **Master plan:** See `../MASTER_PLAN.md` for the 2-week sprint schedule. **Authoritative sequential
  run guide:** `RUNBOOK.md`.

## Data flow

```
Raw audio → ffmpeg 16kHz mono (Stage 1)
  → loudness + denoise (Stage 2)
    → Silero VAD segmentation ≤30s (Stage 3)
      → Whisper-medium draft transcripts (Stage 4)
        → cleanup_drafts.py (flag hallucinations)
          → HUMAN REVIEW (correct text, fill speaker_id, dialect, reviewed=1)
            → data/metadata.csv
              → speaker-independent split (Stage 5)
                → train Whisper + MMS + mBART
                  → evaluate → aggregate → thesis numbers
```

## Conventions

- **Seed:** 42 everywhere (reproducibility)
- **Configs are truth:** hyperparameters live in `configs/*.yaml`, not in code
- **Lazy imports:** heavy libs (torch, transformers, librosa) imported inside functions so lightweight code works without the ML stack
- **Pure-python fallbacks:** WER/CER work without jiwer (for smoke tests)
- **Bootstrap CIs:** 1,000 resamples, 95% CI on all corpus-level metrics (§3.4)

## What NOT to do

- Don't add features beyond what the thesis needs
- Don't modify configs without updating the thesis text (they mirror each other)
- Don't mix related-language data (Nepali, Bhojpuri) into the Tharu test set
- Don't use the NFDIN dictionary extracts in the open CC-BY-SA release without permission
- Don't generate or invent human adequacy ratings — they come from real evaluators only
