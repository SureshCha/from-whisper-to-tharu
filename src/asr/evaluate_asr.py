"""Evaluate a fine-tuned ASR model on a held-out split, with dialect- and source-disaggregated
WER/CER (thesis §5.1.1, Table 5.1 + Figure 5.1).

Writes results/metrics/<model>.json containing aggregate and per-stratum scores. This JSON is one
of the authoritative inputs to src/eval/aggregate.py — the numbers are never typed by hand.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from ..common.config import load_config
from ..common.manifest import Utterance, read_manifest, assert_speaker_independent
from ..common.textmetrics import wer, cer


def transcribe_split(records: List[Utterance], cfg: dict) -> List[str]:
    """Run the fine-tuned model over the split, returning hypotheses aligned to `records`.

    Deliberately does NOT use `transformers.pipeline`. For Whisper checkpoints the ASR pipeline
    asks the feature extractor for token timestamps and then does
        extra["num_frames"] = processed.pop("num_frames")
    which raises KeyError: 'num_frames' when the saved feature extractor does not return that key.
    That is a pipeline/feature-extractor version interaction, not something the caller can pass
    around, so evaluation drives the model directly instead. It also keeps decoding explicit and
    reproducible, which matters because these numbers go into the thesis.

    Handles both architectures used in Table 5.1: Whisper (seq2seq, generate) and MMS/wav2vec2
    (CTC, argmax over logits).
    """
    import torch  # type: ignore
    import librosa  # type: ignore
    from transformers import AutoConfig, AutoProcessor  # type: ignore

    model_dir = cfg["output_dir"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    conf = AutoConfig.from_pretrained(model_dir)
    is_ctc = getattr(conf, "model_type", "") in {"wav2vec2", "wav2vec2-bert", "hubert", "wavlm"}

    processor = AutoProcessor.from_pretrained(model_dir)
    if is_ctc:
        from transformers import AutoModelForCTC as ModelCls  # type: ignore
    else:
        from transformers import AutoModelForSpeechSeq2Seq as ModelCls  # type: ignore
    model = ModelCls.from_pretrained(model_dir).to(device).eval()

    gen_cfg = cfg.get("generation", {}) or {}
    # Mirror the decoding used during training (§4.3.2) rather than inventing new settings here.
    max_new = int(cfg.get("train", {}).get("generation_max_length", 225))
    num_beams = int(gen_cfg.get("num_beams", 1))

    hyps: List[str] = []
    for u in records:
        audio, _ = librosa.load(u.audio_path, sr=16000, mono=True)
        with torch.no_grad():
            if is_ctc:
                inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
                logits = model(inputs.input_values.to(device)).logits
                text = processor.batch_decode(logits.argmax(dim=-1))[0]
            else:
                feats = processor(audio, sampling_rate=16000,
                                  return_tensors="pt").input_features.to(device)
                ids = model.generate(feats, max_new_tokens=max_new, num_beams=num_beams)
                text = processor.batch_decode(ids, skip_special_tokens=True)[0]
        hyps.append(text.strip())
    return hyps


def _grouped_scores(records: List[Utterance], hyps: List[str], key: str) -> Dict[str, dict]:
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, u in enumerate(records):
        groups[getattr(u, key)].append(i)
    out: Dict[str, dict] = {}
    for g, idx in sorted(groups.items()):
        refs = [records[i].text for i in idx]
        hps = [hyps[i] for i in idx]
        out[g] = {"n": len(idx), "wer": 100 * wer(refs, hps), "cer": 100 * cer(refs, hps)}
    return out


def evaluate(records: List[Utterance], hyps: List[str], model_name: str) -> dict:
    refs = [u.text for u in records]
    # Bootstrap 95% CIs on the aggregate metrics (thesis §3.4).
    from ..common.stats import bootstrap_ci, wer_over, cer_over

    n = len(records)
    wer_pt, wer_lo, wer_hi = bootstrap_ci(n, wer_over(refs, hyps))
    cer_pt, cer_lo, cer_hi = bootstrap_ci(n, cer_over(refs, hyps))
    return {
        "model": model_name,
        "n_utterances": n,
        "aggregate": {
            "wer": wer_pt, "wer_ci95": [round(wer_lo, 2), round(wer_hi, 2)],
            "cer": cer_pt, "cer_ci95": [round(cer_lo, 2), round(cer_hi, 2)],
        },
        "by_dialect": _grouped_scores(records, hyps, "dialect"),
        "by_source_type": _grouped_scores(records, hyps, "source_type"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate ASR with dialect/source breakdowns (§5.1.1).")
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--hypotheses", help="optional JSONL of precomputed {id,hyp} to skip inference")
    args = ap.parse_args()
    cfg = load_config(args.config)

    manifest_dir = Path(cfg["manifest_dir"])
    records = read_manifest(manifest_dir / f"{args.split}.jsonl")
    # re-assert speaker independence at evaluation time as a safety net (§3.3.2)
    if args.split == "test":
        train = read_manifest(manifest_dir / "train.jsonl")
        val = read_manifest(manifest_dir / "val.jsonl")
        assert_speaker_independent(train, val, records)

    if args.hypotheses:
        hyp_map = {json.loads(l)["id"]: json.loads(l)["hyp"]
                   for l in Path(args.hypotheses).read_text(encoding="utf-8").splitlines() if l.strip()}
        hyps = [hyp_map[u.utterance_id] for u in records]
    else:
        hyps = transcribe_split(records, cfg)

    result = evaluate(records, hyps, cfg["model_name"])
    out_path = Path(cfg["metrics_out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"Aggregate WER={result['aggregate']['wer']:.1f}  CER={result['aggregate']['cer']:.1f}")


if __name__ == "__main__":
    main()
