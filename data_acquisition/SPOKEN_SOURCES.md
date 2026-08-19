# Collecting *spoken* Tharu (not songs)

This thesis builds a **speech** recognition + translation system for **spoken** use cases (voice
assistants, dictation, search, government services). The training and test data must therefore be
**spoken Tharu**, not sung.

## Why songs don't work as corpus data
- **Sung ≠ spoken acoustics.** Melody, sustained vowels, vibrato and rhythm make singing acoustically
  very different from speech. A WER measured on songs does not describe spoken-language performance —
  so it would not support the thesis's claims.
- **Music backing.** Instrumental tracks overlap the vocals; noise reduction cannot cleanly remove
  music, so transcription degrades badly.
- **Lyrics ≠ everyday language.** Poetic/archaic vocabulary, mismatched with conversational goals.
- **Copyright is worse.** Songs carry composer + lyricist + performer + label rights; they cannot be
  re-released under the project's open licence.

Bottom line: a handful of songs could at most be a tiny, clearly-labelled curiosity subset — never
the core. Build the corpus from spoken sources.

## Suitable *spoken* Tharu sources (look for these)
- **News / radio bulletins** in Tharu (some Nepali broadcasters carry Tharu-language segments).
- **YouTube interviews, talk-shows, vlogs, podcasts** where people *speak* Tharu (not music videos).
- **Awareness / public-information videos** (health, agriculture, elections) produced in Tharu by NGOs
  or government — often clear, single-speaker speech.
- **Recorded conversations / oral histories** (with consent) and community-event *speeches* (not the
  musical performances).
- **Read speech** from volunteers — the cleanest source; see `volunteer/SESSION_GUIDE.md`.

Aim for variety in speaker, dialect (Chitwan/Dangaura/Kathariya), and acoustic condition, and tag each
clip's `dialect` and `source_type` so performance can be reported disaggregated (§3.3.3, §5.1.1).

## Workflow for internet-collected audio
1. **Rights first.** Only collect items you may use. Record the licence/permission per item in
   `sources.csv`; the downloader refuses rows without a verified licence. Copyrighted material cannot
   enter the open release.
2. **Download + normalise:** `python -m data_acquisition.download --sources data_acquisition/sources.csv`.
3. **Triage quality:** `python -m data_acquisition.audio_qc --dir data/raw` → review the report; drop
   `reject` rows (songs, silent, clipped) and fix `review` rows.
4. **Segment + bootstrap transcripts** (Stage 3–4), then **bilingual review** — only `reviewed=1`
   rows enter training/test.
5. Add reviewed rows to `data/metadata.csv` and run `src.data_prep.run_all`.

## Reminder on the public-release plan
The thesis plans a CC-BY-SA corpus release. That is only lawful for material that is your own,
consented, public-domain, or explicitly compatibly-licensed. Keep copyrighted scraped audio (if used
at all) in a **training-only, non-redistributed** subset and say so in §4.2 — do not put it in the
open release.
