# Volunteer recording session guide

Operationalises Appendix B (Volunteer Recording Protocol) and Appendix A (consent). Use this for
each volunteer read-speech session.

## Before the session
1. **Author the prompts.** A native Tharu speaker fills `prompts.csv` with real sentences per dialect
   (Devanagari + ISO 15919), sets `reviewed=1`. Do not auto-generate Tharu text.
2. **Consent.** Send the standalone consent file (`Tharu_Volunteer_Consent_Materials.docx`),
   ideally translated to Tharu/Nepali. The participant reads the Information Sheet and signs the
   Consent Form. Record the **consent_form_id** — no recording is used without it.
3. **Intake.** Add a row to `intake_template.csv`: anonymous `speaker_id` (e.g. `spk_v01`),
   consent_form_id, age range, dialect, region. Never store the real name here.

## During the session (~30–45 min)
- Launch the recorder:
  ```
  python -m data_acquisition.volunteer.record_app --prompts data_acquisition/volunteer/prompts.csv
  ```
- Enter the speaker ID, consent form ID, and dialect. The app gates on a non-empty consent ID.
- The volunteer reads each prompt; click **Save & next**. Clips are written to
  `data/raw/volunteer_sessions/audio/` and a row is appended to `session_metadata.csv`
  (`reviewed=0`, `source_type=volunteer`).

## After the session
1. **Bilingual review.** A reviewer checks each clip's transcript == the prompt text (fix mispronun-
   ciations/misreads), then sets `reviewed=1`. Only reviewed rows enter training/test.
2. **Merge** the reviewed rows into `data/metadata.csv` (same columns).
3. Re-run the corpus build: `python -m src.data_prep.run_all --config configs/data.yaml`.

## Privacy reminders (from the consent terms)
- Released dataset uses anonymous speaker IDs only; the name↔ID map stays in a separate encrypted file.
- Demographic metadata (dialect, age range, region) is released; names/emails/contacts never are.
- Honour withdrawal requests within four weeks (delete clips before public release).
