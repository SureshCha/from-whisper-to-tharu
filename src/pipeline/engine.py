"""The reusable inference engine: Tharu audio -> Tharu transcript -> Nepali + confidence.

Models are loaded lazily and cached, so importing this module is cheap and the demo/eval scripts
share one implementation. Confidence math lives in src/common/confidence.py and is unit-tested
independently of the models.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..common.confidence import (
    ConfidenceWeights, composite_confidence, confidence_band, seq_logprob_to_prob,
)


@dataclass
class PipelineOutput:
    transcript: str
    translation: str
    asr_confidence: float
    mt_confidence: float
    confidence: float
    band: str


class TharuPipeline:
    def __init__(self, asr_model_dir: str, mt_model_dir: str,
                 src_lang: str = "ne_NP", tgt_lang: str = "ne_NP",
                 num_beams: int = 5, weights: Optional[ConfidenceWeights] = None):
        self.asr_model_dir = asr_model_dir
        self.mt_model_dir = mt_model_dir
        self.src_lang, self.tgt_lang, self.num_beams = src_lang, tgt_lang, num_beams
        self.weights = weights or ConfidenceWeights()
        self._asr = None
        self._mt_model = None
        self._mt_tok = None

    # ---- lazy loaders -------------------------------------------------
    def _load_asr(self):
        """Load the ASR model and processor directly.

        Deliberately NOT transformers.pipeline(), for two reasons learned the hard way:

          * The ASR pipeline enables long-form generation as soon as an input exceeds 30s and then
            demands timestamp tokens, raising ValueError. One test utterance is 30.1s, which was
            enough to abort the whole run. Driving the feature extractor directly truncates to the
            30s window instead.
          * The pipeline does not surface per-token scores here, so confidence fell through to a
            hard-coded 0.7 for every utterance — which quietly made the ASR half of the composite
            score in §4.5.1 a constant. Generating directly gives real token probabilities.

        (src/asr/evaluate_asr.py already avoids the pipeline for a sibling bug, KeyError:
        'num_frames'; this brings the engine into line with it.)
        """
        if self._asr is None:
            import torch  # type: ignore
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor  # type: ignore
            device = "cuda" if torch.cuda.is_available() else "cpu"
            processor = AutoProcessor.from_pretrained(self.asr_model_dir)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(self.asr_model_dir).to(device).eval()
            self._asr = (model, processor, device)
        return self._asr

    def _load_mt(self):
        if self._mt_model is None:
            import torch  # type: ignore
            from transformers import (  # type: ignore
                MBart50TokenizerFast, MBartForConditionalGeneration,
            )
            self._mt_tok = MBart50TokenizerFast.from_pretrained(self.mt_model_dir)
            self._mt_tok.src_lang = self.src_lang
            self._mt_model = MBartForConditionalGeneration.from_pretrained(self.mt_model_dir)
            if torch.cuda.is_available():
                self._mt_model = self._mt_model.cuda()
        return self._mt_model, self._mt_tok

    # ---- inference ----------------------------------------------------
    def transcribe(self, audio, sample_rate: int = 16000):
        """Return (transcript, asr_confidence in [0,1]) from mean generated-token probability."""
        import torch  # type: ignore

        model, processor, device = self._load_asr()
        # The feature extractor pads/truncates to Whisper's 30s window, so an over-long clip is
        # clipped rather than silently switching the model into long-form timestamp mode.
        feats = processor(audio, sampling_rate=sample_rate,
                          return_tensors="pt").input_features.to(device)
        with torch.no_grad():
            gen = model.generate(feats, max_new_tokens=225,
                                 output_scores=True, return_dict_in_generate=True)
        text = processor.batch_decode(gen.sequences, skip_special_tokens=True)[0].strip()

        # Mean log-probability of the tokens the model actually chose. compute_transition_scores
        # handles the beam/greedy bookkeeping; -inf entries are padding past the end of a sequence.
        try:
            trans = model.compute_transition_scores(
                gen.sequences, gen.scores, normalize_logits=True)[0]
            finite = trans[torch.isfinite(trans)]
            avg_lp = float(finite.mean()) if finite.numel() else None
        except Exception:
            avg_lp = None
        conf = seq_logprob_to_prob(avg_lp) if isinstance(avg_lp, float) else 0.7
        return text, conf

    def translate(self, tharu_text):
        """Return (nepali_text, mt_confidence in [0,1]) from the beam hypothesis score."""
        import math
        import torch  # type: ignore
        model, tok = self._load_mt()
        enc = tok(tharu_text, return_tensors="pt", truncation=True, max_length=200)
        if torch.cuda.is_available():
            enc = {k: v.cuda() for k, v in enc.items()}
        gen = model.generate(
            **enc, forced_bos_token_id=tok.lang_code_to_id[self.tgt_lang],
            num_beams=self.num_beams, max_length=200,
            output_scores=True, return_dict_in_generate=True,
        )
        text = tok.batch_decode(gen.sequences, skip_special_tokens=True)[0].strip()
        # sequences_scores is the length-normalised log-prob of the chosen beam
        score = getattr(gen, "sequences_scores", None)
        avg_lp = float(score[0]) if score is not None else math.log(0.7)
        return text, seq_logprob_to_prob(avg_lp)

    def run(self, audio) -> PipelineOutput:
        transcript, asr_conf = self.transcribe(audio)
        translation, mt_conf = self.translate(transcript)
        score = composite_confidence(asr_conf, mt_conf, self.weights)
        return PipelineOutput(
            transcript=transcript, translation=translation,
            asr_confidence=asr_conf, mt_confidence=mt_conf,
            confidence=score, band=confidence_band(score),
        )
