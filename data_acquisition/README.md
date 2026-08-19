# Data acquisition

Legitimate, rights-respecting ways to assemble the Tharu corpus. **There is no Tharu speech data to
simply download** — that absence is the thesis premise. Bulk-scraping copyrighted broadcast/YouTube
audio and re-releasing it under CC-BY-SA would violate copyright/ToS *and* the consent-based ethics of
Chapter 3, so it is deliberately not supported here. Everything below either has a verified licence,
explicit consent, or is openly published.

## The four routes

### 1. Volunteer recordings  (`volunteer/`)  — primary, most defensible
Collect new audio under the consent form. A native speaker authors the prompts (`prompts.csv`); the
Gradio app (`record_app.py`) runs sessions and writes labelled clips + metadata; a bilingual reviewer
verifies transcripts. See `volunteer/SESSION_GUIDE.md`. Consent is enforced in the app.

### 2. Rights-cleared URLs  (`download.py` + `sources.template.csv`)
For content you may lawfully use: your own/volunteer media, explicitly CC/public-domain items, or
channels that granted permission. Copy `sources.template.csv` → `sources.csv`, fill one row per item
**with a verified `license`**, then:
```
python -m data_acquisition.download --sources data_acquisition/sources.csv --dry-run   # check licences
python -m data_acquisition.download --sources data_acquisition/sources.csv --out data/raw
```
Rows without a verified licence are refused. A provenance + licence log is written to
`data/raw/provenance.jsonl`.

### 3. Open related-language data  (`fetch_open_data.py`, `open_data_survey.md`)
No open Tharu data exists, but **OpenSLR Nepali (SLR54/SLR43, CC-BY-SA-4.0)** and **AI4Bharat
IndicVoices (incl. Maithili, Bhojpuri)** are open and ideal for **transfer-learning / intermediate
fine-tuning** before the Tharu fine-tune. See `open_data_survey.md` for the full table and licences.
```
python -m data_acquisition.fetch_open_data --corpus slr43            # small; good first
python -m data_acquisition.fetch_open_data --corpus slr54 --shards 0 # large; pick shards
```
**Never mix related-language data into the Tharu test set** — it aids the model, it is not "Tharu data".

### 4. Endangered-language archives  (`archive_requests/`)
ELAR / SIL / PARADISEC may hold Tharu field recordings, but typically under **CC-BY-NC** and behind
permission. Draft request emails are in `archive_requests/`. Note the non-commercial licence likely
conflicts with the thesis's CC-BY-SA / commercial-use plan — clarify with the depositor first.

## How each route feeds the pipeline
All routes converge on `data/metadata.csv` (one reviewed utterance per row — see `../data/README.md`).

**Before building splits, `audio_path` must be a per-utterance file** (one row = one file — see
`../data/README.md`). If your transcription worksheet has many rows sharing one long source
recording (typical when several utterances were transcribed from a single YouTube/broadcast file),
cut real per-utterance clips first:
```
python -m data_acquisition.cut_segments \
    --worksheet <segments worksheet with start_s/end_s> --source-audio <the shared recording> \
    --metadata data/metadata.csv --out-dir data/processed/segments
```
Rows still pointing at a shared file when you build splits are automatically excluded (not
silently mis-trained on) — see the warning `src/data_prep/run_all.py` prints.

Then build the speaker-independent splits:
```
python -m src.data_prep.run_all --config configs/data.yaml
```

If you've added `nepali_text` translations or new dictionary entries, refresh the parallel MT
corpus too:
```
python -m data_acquisition.build_mt_corpus
```

## Requirements
`yt-dlp` and `ffmpeg` on PATH (route 2); `gradio`, `soundfile`, `librosa`, `scipy` (routes 1 and
segment-cutting). All in `../requirements.txt`.
