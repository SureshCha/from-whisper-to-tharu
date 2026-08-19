# Open & related-language speech data survey

Surveyed 2026-06-27. **There is no openly-licensed Tharu speech corpus** on Common Voice, OpenSLR,
or the major Indic collections — which is the premise of the thesis. What *does* exist, and is
genuinely open, is data for **Nepali and other related Indo-Aryan languages**. These cannot stand in
for the Tharu test set, but they are directly useful for **transfer learning / intermediate
fine-tuning** before the final Tharu fine-tune, and they match the thesis's transfer-learning design
(Nepali is the "nearest in-vocabulary relative" used for the mBART ne_NP tagging).

> **Integrity note.** Related-language data improves the *model*; it never becomes "Tharu data".
> Every reported Tharu metric must come from the real, human-verified Tharu test set. Related-language
> corpora are a pre-training/augmentation aid only, and their use must be stated in §4.2.

## Linguistic basis for transfer (why these relatives help)

Tharu sits in the **Eastern Indo-Aryan** continuum and is closely related to **Bhojpuri (bho)**,
**Maithili (mai)**, and **Awadhi (awa)**; Nepali (npi) is the contact/roofing language and the
"nearest in-vocabulary relative" used for the mBART `ne_NP` tagging. The Tharu cluster itself spans
several ISO 639-3 codes — Chitwania **the**, Dangaura **thl**, Kathariya **tkt**, Rana **thr**,
Kochila **thq** — which is also why dialect-disaggregated evaluation matters (§3.3.3). Shared core
vocabulary and phonology with bho/mai/awa/npi is what makes intermediate fine-tuning on these
relatives a principled step, not just a data-volume hack. Cite this proximity when justifying the
transfer approach (§3.6.3 / §4.2).

## Directly usable (open licence, verified)

| Resource | Language(s) | Size | Licence | Use here |
|----------|-------------|------|---------|----------|
| **OpenSLR SLR54** — Large Nepali ASR | Nepali | ~157k utterances | **CC-BY-SA 4.0** | Best transfer source for Tharu ASR; same licence as our release. https://www.openslr.org/54/ |
| **OpenSLR SLR43** — Nepali TTS | Nepali | ~2k utterances, clean | **CC-BY-SA 4.0** | Clean read speech; useful for acoustic adaptation. https://www.openslr.org/43/ |
| **AI4Bharat IndicVoices / IndicVoices-R** | 22 Indian langs incl. **Maithili (mai), Bhojpuri (bho), Awadhi (awa)** | 1,700+ h (IV-R) | Open (research + commercial) | Closest *relatives* of Tharu; intermediate fine-tuning. Confirm per-language coverage on the HF card. https://ai4bharat.iitm.ac.in/datasets/indicvoices |
| **Mozilla Common Voice** | Nepali (no Tharu) | growing | **CC0** | Extra Nepali read speech; CC0 is maximally permissive. https://commonvoice.mozilla.org |

## Notes / cautions
- **AI4Bharat licence**: confirm the exact per-dataset licence on the HF dataset card before
  redistribution; "open for commercial use" is stated but pin the SPDX licence per release.
- **Bhojpuri**: see also the recent paper "Recognizing Every Voice: Towards Inclusive ASR for Rural
  Bhojpuri Women" (arXiv 2506.09653) — check whether its data is released and under what terms.
- **Endangered-language archives** (ELAR, SIL, PARADISEC) may hold Tharu field recordings, but almost
  all are **CC-BY-NC** (non-commercial) and access-gated — incompatible with the CC-BY-SA / commercial
  terms in the consent form unless renegotiated. See `archive_requests/`.

## Recommended use in the pipeline
1. **Intermediate fine-tune** Whisper-small / MMS on SLR54 (Nepali) first, then fine-tune on the Tharu
   training partition. This is a standard low-resource transfer step and is likely to lower Tharu WER.
2. Optionally add Maithili/Bhojpuri (IndicVoices) to the intermediate stage for closer dialectal cover.
3. Keep the Tharu **test** set pristine and Tharu-only — never mix related-language data into eval.

To wire SLR54 as an intermediate stage, point `configs/whisper_small.yaml` at a two-phase schedule
(intermediate → Tharu) or run a separate intermediate fine-tune and use its checkpoint as `base_model`.
