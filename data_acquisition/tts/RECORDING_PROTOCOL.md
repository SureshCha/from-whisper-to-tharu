# TTS recording protocol — building a Tharu voice (Phase 1)

Goal: a **single-speaker, studio-consistent** Tharu corpus suitable for fine-tuning a text-to-speech
voice. This is a *different recording task* from the ASR corpus — read the next section before
assuming any existing audio can be reused.

---

## Why the ASR corpus cannot be reused for TTS

ASR and TTS want opposite properties from their training data:

| Property | ASR wants | TTS wants |
|---|---|---|
| Speakers | **many** (learn to generalise across voices) | **exactly one** (learn one consistent voice) |
| Recording conditions | varied; noise is useful robustness training | **uniform**; noise is baked into the output voice |
| Background noise | tolerable | **fatal** — the model learns to synthesise the noise too |
| Prosody/style | natural, spontaneous, code-mixed | clean, evenly paced, consistent register |
| Volume needed | hours across many speakers | **≥30 min** *from one speaker* (rough); 5–20 h (production) |

The current ASR corpus is ~17 minutes of noisy YouTube audio spread over 6 speakers — a maximum of
**5.5 minutes from any single speaker**. That is not "nearly enough for TTS"; it is the wrong shape
of data entirely. TTS needs a purpose-made recording session.

---

## Consent — read this first

**The existing Appendix A consent does NOT cover voice synthesis.** It permits use of recordings to
"train a Tharu speech recognition model" and warns only that listeners may *recognise* the speaker's
voice in published recordings. Building a TTS voice from someone's recordings means a system can
**generate new speech in their voice** — a materially different and greater risk (their voice could
be made to say things they never said).

Therefore:
- Do **not** use any existing volunteer recording for TTS training.
- Any speaker recorded for TTS must sign the **voice-synthesis consent addendum**
  (`CONSENT_ADDENDUM_voice_synthesis.md`, and the participant-facing
  `Tharu_TTS_Voice_Consent_Addendum.docx` in the Data Science folder).
- **Strongly recommended: the researcher records their own voice.** As a native Tharu speaker, this
  removes the third-party consent risk entirely and gives full control over the resulting voice
  model. This is the recommended route for the first Tharu voice.

---

## Equipment and environment

- **Room:** the quietest available. Soft furnishings help; avoid bare walls, fans, fridges, traffic,
  and outdoor recording. Record at a consistent time of day if ambient noise varies.
- **Mic:** any decent USB/headset mic, or a modern phone. **Consistency matters more than quality** —
  use the same mic, same distance, same room, same settings for every session.
- **Distance:** roughly a hand's width from the mouth, slightly off-axis to reduce plosive blasts.
- **Format:** WAV, 16-bit or better, ≥22.05 kHz (48 kHz ideal — you can always downsample; you
  cannot add back what wasn't captured). Do **not** record straight to a lossy format.
- **Levels:** peaks around −6 to −3 dBFS. Never let it clip.

## Session discipline (this is what makes or breaks a voice)

- **One speaker only.** Never mix speakers into one voice model.
- **Even pace and neutral register.** Read as if narrating clearly, not performing.
- **Consistent energy across sessions** — a voice recorded half-tired and half-energetic produces an
  unstable model. Keep sessions to 20–30 minutes, take breaks, and stop when your voice tires.
- **One prompt per file.** Silence of ~0.3 s at the start and end, no more.
- **Re-record rather than edit** a fluffed line. Mark and redo.
- **Log everything** in `tts_manifest.csv` (below) as you go, not afterwards.

## Prompt design

The prompts must be **native-authored Tharu**, verified by a native speaker — do not machine-generate
Tharu text for a speaker to read, as errors then get baked into the voice.

Aim for phonetic coverage, not just quantity:
- Cover every Tharu vowel and consonant, including the sounds that differ from Nepali.
- Include a range of sentence lengths (3–20 words) and both statement and question intonation.
- Include the numbers, dates, and high-frequency everyday phrases the product will actually speak.
- Reuse the reviewed transcripts in `data/metadata.csv` as a prompt source where they are clean
  sentences — the wording is already verified Tharu.

## Volume targets

| Stage | Duration (single speaker) | Expected result |
|---|---|---|
| Minimum viable | ~30 min | rough but recognisable fine-tune of a Nepali/multilingual base |
| Good | 1–3 h | usable product voice |
| Production | 5–20 h+ | natural, stable, expressive |

Start with 30–60 minutes, train, listen, and only then decide whether to scale — it is far better to
discover a setup problem after 30 minutes than after 10 hours.

## Manifest

Log one row per recorded prompt in `data/tts/tts_manifest.csv`:

```
utterance_id,audio_path,text,speaker_id,consent_ref,dialect,recorded_utc,mic,room,notes
```

`consent_ref` must reference a signed voice-synthesis addendum. Rows without one are not eligible
for TTS training — the same gate principle as `reviewed=1` in the ASR corpus.

## Quality control

Run the existing QC tool over the recordings — it already checks the things that ruin a TTS corpus:
```
python -m data_acquisition.audio_qc --dir data/tts/raw
```
For TTS, be **stricter** than for ASR. Reject, don't merely flag:
- any clipping at all
- `silence_ratio` suggesting long dead air or truncated speech
- a noise floor noticeably higher than your other files (inconsistency is the enemy)
- anything with a second voice, background music, or audible room change

## Then what

Fine-tune a multilingual TTS base on the resulting corpus — MMS-TTS Nepali (`facebook/mms-tts-npi`,
the Phase-0 voice already wired into `src/tts/`) is the natural starting point, since it shares the
script and much of the phonology. VITS/Piper/Coqui are the other common routes. Keep the Phase-0
Nepali voice as the fallback until the Tharu voice measurably beats it in a listening test with
native speakers.
