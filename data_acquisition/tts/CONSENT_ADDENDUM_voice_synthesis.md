# Consent addendum — voice synthesis (text-to-speech)

**Why this addendum exists.** The original Participant Information Sheet and Consent Form
(thesis Appendix A) cover using recordings to build a Tharu **speech recognition** system — a system
that *listens*. They do not cover building a system that *speaks in the participant's voice*. That is
a materially different and greater risk, so it requires its own explicit, separately-signed consent.
Recordings collected under the original consent must **not** be used for voice synthesis.

This markdown file is the working master. The participant-facing version to print, translate into
Tharu and Nepali, and sign is `Tharu_TTS_Voice_Consent_Addendum.docx` (Data Science folder).

---

## Part 1 — Information for participants

### 1. What is being asked
You are being asked for permission to use recordings of your voice to build a **speaking** Tharu
system: software that can read Tharu text aloud in a voice modelled on yours.

### 2. How this differs from the earlier consent
Earlier you may have agreed to your recordings being used to teach a computer to **understand**
spoken Tharu. This is different. Here, the computer learns to **produce** speech that sounds like
you. Once trained, it can say sentences you never recorded and never said.

### 3. What this means in practice — please read carefully
- The system could generate Tharu speech in a voice recognisably similar to yours.
- People who know you may believe a generated recording is genuinely you.
- Once a voice model is released publicly, it cannot be fully recalled — others may already have
  copied it.
- This is the main risk of taking part, and it is the reason this separate consent exists.

### 4. What we will do to limit the risk
- Your recordings and any voice model built from them are used **only** for the purposes you tick below.
- Any audio the system generates is **labelled as machine-generated** wherever it is presented.
- The voice model is kept **separate** from the speech-recognition parts of the project, so it can be
  withdrawn or deleted without affecting the rest of the research.
- We will **not** use your voice for advertising, political content, impersonation, or any purpose
  designed to make people believe a generated recording is genuinely you.
- Decisions about public release of a Tharu voice will be referred to a Tharu community body rather
  than taken by the researcher alone.

### 5. Withdrawal
You may withdraw at any time and without giving a reason. On withdrawal we will delete your
recordings and stop using the voice model built from them, and we will not include it in future
releases. If a model has already been publicly released, we cannot recall copies other people have
already downloaded — please consider this before agreeing to public release below.

### 6. Storage
Recordings and your consent form are stored on password-protected storage accessible only to the
researcher. Your name is never published alongside the voice model; the link between your identity
and the voice is kept separately and is not released.

### 7. Questions
Contact the researcher at [Your email], or the supervisor, Manoj Shrestha, at [Supervisor email],
if you would prefer to speak to someone other than the researcher.

---

## Part 2 — Consent Form (voice synthesis)

Project: *From Whisper to Tharu* — Tharu speech technology
Researcher: [Your full name]  |  Supervisor: Manoj Shrestha
Original consent reference (if any): ............................

Please initial each box you agree to. **You may agree to some and not others.** Leave blank anything
you do not agree to.

☐  I confirm I have read and understood this addendum, and I understand it is **separate** from any
   earlier consent I gave about speech recognition.

☐  I understand that a system built from my recordings can **generate new Tharu speech in a voice
   resembling mine**, including sentences I never said.

☐  I agree to my recordings being used to train a Tharu text-to-speech (speaking) model.

☐  I agree that this voice model may be used **for research and for non-commercial Tharu language
   tools** (for example, reading Tharu text aloud for people who cannot easily read).

☐  I agree that the voice model may be **released publicly** so others can build Tharu tools with it.
   *(Optional — you can agree to the item above and decline this one, in which case the voice stays
   private to this project.)*

☐  I agree that samples of the generated voice may be included in academic publications, the
   researcher's MSc thesis, and demonstrations.

☐  I understand that generated audio will always be labelled as machine-generated.

☐  I confirm I am 18 years of age or older.

☐  I understand that my name will not be published alongside the voice model.

**Participant**

Full name (printed): ..............................................................

Signature: ..............................................................   Date: ......................

**Researcher**

Name: [Your full name]

Signature: ..............................................................   Date: ......................

*Two copies are signed: one retained by the researcher, one given to the participant.*

---

## Note for the researcher

If **you** are the voice talent (the recommended route for the first Tharu voice), this addendum is
still worth completing for your own recordings: it documents the scope of use, keeps the ethics file
complete, and models the practice you would expect of anyone else contributing a voice. Reference the
signed addendum in the `consent_ref` column of `data/tts/tts_manifest.csv` — rows without a
`consent_ref` are not eligible for TTS training.
