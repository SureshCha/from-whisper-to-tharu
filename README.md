# Tharu Speech-to-Translation Pipeline

Reproducible code for the MSc thesis *"From Whisper to Tharu"* — the first end-to-end
speech-to-text-translation pipeline for the Tharu language (Nepal), built by transfer
learning from multilingual pre-trained models.

```
Tharu audio  ──▶  ASR (Whisper-small, fine-tuned)  ──▶  Tharu transcript
                                                          │
                                                          ▼
                                   MT (mBART-50, fine-tuned, Tharu→Nepali)
                                                          │
                                                          ▼
                                              Nepali translation + confidence
```

This repository is the **single source of truth for every number reported in the thesis**.
Each metric in Chapter 5 (Tables 5.1–5.4, Figure 5.1) is produced by `src/eval/aggregate.py`
from the raw outputs of the training/evaluation scripts. **No result is hand-entered.**

The hyperparameters in `configs/` are the single source of truth — the thesis text must always be
updated to match whatever a config actually specifies, never the other way round. §4.3.2/§4.4.2
describe the **full-corpus** (11h+) schedule; while the corpus is at pilot scale, `configs/*.yaml`
are deliberately scaled down from those values (see the comment block at the top of
`configs/whisper_small.yaml`) so a tiny dataset isn't trained for ~1,000 needless epochs. Check
each config's own header comment for what it actually mirrors right now.

---

## 1. Environment

The real training run is intended for a CUDA GPU (e.g. Google Colab / a workstation GPU).
Python 3.10–3.11 is recommended for the full stack (PyTorch wheels are most reliable there).

```bash
python -m venv .venv && source .venv/bin/activate   # or use Colab
pip install -r requirements.txt
# ffmpeg must be on PATH for audio decoding/resampling
```

> The lightweight subset (numpy, pandas, matplotlib, pyyaml, jiwer, sacrebleu) is enough to
> run the smoke test and regenerate tables/figures from existing metric files without a GPU.

## 2. Corpus layout

See `data/README.md`. Place raw audio under `data/raw/<source>/` and a metadata CSV at
`data/metadata.csv` with one row per recording (speaker_id, dialect, source_type, path, …).
Audio and any personally identifying material are git-ignored.

## 3. End-to-end run order

**See `RUNBOOK.md` for the full, current, step-by-step sequence** (data → training notebooks →
human evaluation → thesis numbers) — it is the authoritative guide and is kept up to date as the
project evolves. Summary of the core commands, run from the repo root:

> The commands below show the single-arm shape for brevity. The actual thesis run uses two ablation
> arms sharing identical val/test splits — `realonly` (control: `configs/data_realonly.yaml`,
> `configs/whisper_small_realonly.yaml`, `configs/pipeline.yaml`) and `augmented` (treatment, +180
> filtered TTS-synthesised training utterances: `configs/data_augmented.yaml`,
> `configs/whisper_small_augmented.yaml`, `configs/pipeline_augmented.yaml`). Pass the arm's config
> to each step below instead of the generic `configs/data.yaml` / `configs/whisper_small.yaml`.

```bash
# 0. If any utterance's audio_path is a long recording shared by multiple rows, cut real
#    per-utterance clips first (required — see data/README.md "One row = one file"):
python -m data_acquisition.cut_segments --worksheet <segments.csv> --source-audio <recording> \
    --metadata data/metadata.csv --out-dir data/processed/segments

# 1. Build/refresh the parallel MT corpus from the dictionary + any reviewed sentence pairs
python -m data_acquisition.build_mt_corpus

# 2. Stage 5: speaker-independent split (writes data/manifests/{train,val,test}.jsonl)
#    Rows whose audio_path is still shared by >1 row are excluded — read the printed warning.
python -m src.data_prep.run_all --config configs/data.yaml

# 3. Train + evaluate [GPU — run via the Colab/Kaggle notebooks in the repo root, not locally]
python -m src.asr.train_whisper   --config configs/whisper_small.yaml
python -m src.asr.evaluate_asr    --config configs/whisper_small.yaml --split test
python -m src.mt.train_mbart      --config configs/mbart50.yaml
python -m src.mt.evaluate_mt      --config configs/mbart50.yaml --split test

# 4. End-to-end pipeline + human-rating ingest (Table 5.3 / H3 — ratings from real evaluators only)
python -m src.pipeline.run_pipeline --config configs/pipeline.yaml --split test

# 5. Aggregate everything the thesis needs
python -m src.eval.aggregate

# Interactive demo
python -m src.demo.app
```

Outputs land in `results/`:
- `results/metrics/*.json` — raw per-run metrics (written by the eval scripts)
- `results/tables/table_5_1.csv … table_5_4.csv`
- `results/figures/figure_5_1_dialect_wer.png`

## 4. Reproducibility

- All randomness is seeded from `seed` in each config (default 42).
- The **speaker-independent** split (no speaker in both train and test) is enforced in
  `src/data_prep/partition.py` and asserted again at evaluation time.
- Configs are copied into each run's output dir so a result can always be traced to its settings.

## 5. Smoke test (no GPU, no corpus)

```bash
python -m tests.smoke_test
```
Exercises the corpus-independent logic — speaker-independent partitioning, composite confidence
scoring, and the full table/figure aggregation on tiny synthetic metric files — and asserts the
expected artifacts are produced.

## Repository map

| Path | Purpose | Thesis ref |
|------|---------|-----------|
| `src/data_prep/` | 5-stage corpus preparation | §4.2 |
| `src/asr/` | Whisper-small + MMS fine-tune & eval | §4.3 |
| `src/mt/` | mBART-50 fine-tune & eval | §4.4 |
| `src/pipeline/` | end-to-end + confidence scoring | §4.5 |
| `src/demo/` | Gradio demo app | §4.5.2 |
| `src/eval/` | tables & figures (authoritative numbers) | Ch 5 |
| `src/common/` | config, seeding, manifest, metrics helpers | — |
| `configs/` | hyperparameters (pilot-scaled — see each file's header) | §4.2–4.4 |
| `data_acquisition/` | rights-gated download, audio QC, `cut_segments.py`, `build_mt_corpus.py`, dictionary extraction, volunteer app | §3.2, §4.2, §4.4 |

## What is in this repository, and what is not

This is the public code release for the MSc thesis *From Whisper to Tharu* (Suresh Chaudhary,
Softwarica College of IT & E-Commerce / Coventry University). It contains everything needed to
reproduce the method, and deliberately excludes material that may not be redistributed.

**Included** — the full pipeline source (`src/`), all configuration files whose hyperparameters mirror
the thesis text (`configs/`), the data-acquisition and corpus-preparation scripts
(`data_acquisition/`), the test suite (`tests/`), the measured metrics and generated tables and
figures (`results/`), and the speaker-independent partition manifests (`data/manifests_*`).

**Excluded, and why**

| Withheld | Reason |
|---|---|
| Audio recordings | Third-party copyrighted video; research use only |
| Transcripts and Nepali translations | Derived from that copyrighted audio |
| NFDIN Tharu–Nepali–English dictionary pairs | Obtained for research and citation only, no redistribution permission (Chaudhari et al., 2023) |
| Comparative-thesis sentence pairs | Same terms |
| Human adequacy ratings | Identifiable evaluator judgements |
| Trained model weights | Too large for a code repository; available on request |

The partition manifests carry `utterance_id`, `speaker_id`, `dialect`, `split`, duration and segment
timings, with the transcript fields removed. That is enough to verify the speaker-independent
partitioning the thesis reports, and to confirm no speaker appears in more than one split, without
republishing the transcripts themselves.

Code is released under Apache 2.0 (`LICENSE`). The corpus, where it can be released at all, is
intended for CC-BY-SA; see the thesis Section 3.6 for the licensing and community-governance
position.
