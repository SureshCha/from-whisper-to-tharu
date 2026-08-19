"""Speech synthesis (voice output) for the Tharu pipeline.

PHASE 0 — honest scope. There is no Tharu TTS model, and none is trained here. This package reads
Tharu Devanagari text using a **Nepali** voice model, exploiting the shared script and high lexical
overlap between Nepali and Tharu. The result is an intelligibility aid, NOT authentic Tharu speech:
prosody, vowel length, and Tharu-specific phonemes will carry a Nepali accent.

Why this is still worth shipping: the thesis's own problem framing notes low first-language literacy
among Tharu speakers, so a text-only pipeline serves only literate users. Voice output is what
extends the tool to speakers who cannot comfortably read — a capability argument (§1.5.2), not a
cosmetic feature.

Phase 1 (future work) is a real Tharu voice, fine-tuned on a purpose-recorded single-speaker corpus.
That requires consent explicitly covering voice synthesis, which the current Appendix A consent does
NOT provide — see data_acquisition/tts/ for the protocol and consent addendum.
"""
