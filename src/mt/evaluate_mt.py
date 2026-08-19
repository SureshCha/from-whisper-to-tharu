"""Evaluate a fine-tuned mBART-50 MT model on held-out pairs (thesis §5.1.2, Table 5.2).

Reports BLEU and chrF (sacrebleu) with 95% bootstrap CIs. The direction is taken from the config's
`direction` field, so the same script evaluates Tharu->Nepali (the thesis-reported direction, H2),
Tharu->English, or the reverse Tharu-generating directions. Writes the config's `metrics_out`;
only results/metrics/mt_mbart50.json is read by src/eval/aggregate.py for the thesis tables.

CAUTION when reading reverse-direction (Tharu-generating) scores: BLEU/chrF against a single
reference are a weak proxy for a low-resource generation target, and for nepali_to_tharu both sides
carry the same ne_NP tag (see train_mbart.py's note). Treat those numbers as indicative only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from ..common.config import load_config
from ..common.textmetrics import bleu, chrf
from .corpus import load_pairs_for_config, by_split, direction_is_reversed


def translate(pairs, model_dir: str, src_lang: str, tgt_lang: str, num_beams: int, max_length: int) -> List[str]:
    import torch  # type: ignore
    from transformers import MBart50TokenizerFast, MBartForConditionalGeneration  # type: ignore

    tok = MBart50TokenizerFast.from_pretrained(model_dir)
    tok.src_lang = src_lang
    model = MBartForConditionalGeneration.from_pretrained(model_dir)
    if torch.cuda.is_available():
        model = model.cuda()
    forced = tok.lang_code_to_id[tgt_lang]
    out: List[str] = []
    for p in pairs:
        enc = tok(p.source, return_tensors="pt", truncation=True, max_length=max_length)
        if torch.cuda.is_available():
            enc = {k: v.cuda() for k, v in enc.items()}
        gen = model.generate(**enc, forced_bos_token_id=forced,
                             num_beams=num_beams, max_length=max_length)
        out.append(tok.batch_decode(gen, skip_special_tokens=True)[0].strip())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate an mBART-50 Tharu MT model, either direction (§5.1.2).")
    ap.add_argument("--config", default="configs/mbart50.yaml")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    cfg = load_config(args.config)

    pairs = by_split(load_pairs_for_config(cfg))[args.split]
    refs = [p.target for p in pairs]
    print(f"Direction: {cfg['direction']}  "
          f"(Tharu is the {'target' if direction_is_reversed(cfg['direction']) else 'source'})")
    print(f"Evaluating {len(pairs)} {args.split} pair(s)")

    hyps = translate(pairs, cfg["output_dir"], cfg["src_lang"], cfg["tgt_lang"],
                     cfg["generation"]["num_beams"], cfg["generation"]["max_length"])

    # Bootstrap 95% CIs on corpus BLEU/chrF (thesis §3.4): resample sentence pairs with replacement.
    from ..common.stats import bootstrap_ci

    n = len(pairs)
    bleu_pt, bleu_lo, bleu_hi = bootstrap_ci(
        n, lambda idx: bleu([refs[i] for i in idx], [hyps[i] for i in idx]))
    chrf_pt, chrf_lo, chrf_hi = bootstrap_ci(
        n, lambda idx: chrf([refs[i] for i in idx], [hyps[i] for i in idx]))
    result = {
        "model": cfg["model_name"],
        "direction": cfg["direction"],
        "n_pairs": n,
        "fine_tuned": {
            "bleu": bleu_pt, "bleu_ci95": [round(bleu_lo, 2), round(bleu_hi, 2)],
            "chrf": chrf_pt, "chrf_ci95": [round(chrf_lo, 2), round(chrf_hi, 2)],
        },
    }
    out_path = Path(cfg["metrics_out"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"BLEU={result['fine_tuned']['bleu']:.1f}  chrF={result['fine_tuned']['chrf']:.1f}")


if __name__ == "__main__":
    main()
