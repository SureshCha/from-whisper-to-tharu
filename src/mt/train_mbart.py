"""Fine-tune mBART-50 for Tharu translation in either direction (thesis §4.4.2).

Tharu has no mBART-50 language code, so wherever Tharu appears it is tagged with Nepali's code
(ne_NP) — the Masakhane workaround for closely-related languages — letting mBART's Nepali
embeddings serve as the starting point. Hyperparameters come from the chosen config
(e.g. configs/mbart50.yaml: lr 3e-5, 250 warmup, effective batch 8, label smoothing 0.1, beam 5).

The direction is set entirely by the config's `direction` field:
    configs/mbart50.yaml           tharu_to_nepali   (thesis-evaluated, H2)
    configs/mbart50_en.yaml        tharu_to_english
    configs/mbart50_ne2th.yaml     nepali_to_tharu   (generates Tharu)
    configs/mbart50_en2th.yaml     english_to_tharu  (generates Tharu)

NOTE on the reverse (Tharu-generating) directions: because Tharu must borrow Nepali's language
code, a nepali_to_tharu model has the SAME tag on both sides (ne_NP -> ne_NP) and cannot rely on
the language tag to tell input from output — it has to learn the mapping from the data alone.
Expect this direction to be weaker than english_to_tharu, where the tags at least differ.
Reverse-direction results are not part of the thesis's reported hypotheses (see §4.4.1 and
CLAUDE.md) unless that is deliberately decided and the ethical argument there is revised.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..common.config import load_config, save_config_copy
from ..common.seeding import seed_everything
from .corpus import load_pairs_for_config, by_split, direction_is_reversed


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune mBART-50 for Tharu MT, either direction (§4.4.2).")
    ap.add_argument("--config", default="configs/mbart50.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 42))

    import torch  # type: ignore
    from datasets import Dataset  # type: ignore
    from transformers import (  # type: ignore
        MBart50TokenizerFast, MBartForConditionalGeneration,
        Seq2SeqTrainer, Seq2SeqTrainingArguments, DataCollatorForSeq2Seq,
    )

    # Belt and braces with HF_HUB_DISABLE_PROGRESS_BARS: the weight-loading bar is one enormous
    # \r-delimited line (~1.2MB for this model) that overruns Kaggle's per-line log limit and hides
    # every message printed after it. Silence it so the run is actually observable.
    from transformers.utils import logging as hf_logging  # type: ignore
    hf_logging.disable_progress_bar()

    tok = MBart50TokenizerFast.from_pretrained(cfg["base_model"])
    tok.src_lang = cfg["src_lang"]   # Tharu is tagged ne_NP wherever it appears (§4.4.2)
    tok.tgt_lang = cfg["tgt_lang"]
    model = MBartForConditionalGeneration.from_pretrained(cfg["base_model"])
    print("Model loaded.", flush=True)

    # Orientation comes from cfg["direction"] ('<source>_to_<target>'); the TSV is always
    # Tharu-first on disk and is swapped here when Tharu is the generation target.
    reverse = direction_is_reversed(cfg["direction"])
    pairs = by_split(load_pairs_for_config(cfg))
    print(f"Direction: {cfg['direction']}  (Tharu is the {'target' if reverse else 'source'})", flush=True)
    print(f"Pairs: train={len(pairs['train'])} val={len(pairs['val'])} test={len(pairs['test'])}", flush=True)

    def to_ds(split_pairs):
        def gen():
            for p in split_pairs:
                model_inputs = tok(p.source, text_target=p.target,
                                   truncation=True, max_length=200)
                yield model_inputs
        return Dataset.from_generator(gen)

    print("Tokenising...", flush=True)
    train_ds, val_ds = to_ds(pairs["train"]), to_ds(pairs["val"])
    print(f"Tokenised: train={len(train_ds)} val={len(val_ds)}", flush=True)

    t = cfg["train"]
    targs = Seq2SeqTrainingArguments(
        output_dir=cfg["output_dir"],
        learning_rate=t["learning_rate"],
        lr_scheduler_type=t["lr_scheduler"],
        warmup_steps=t["warmup_steps"],
        num_train_epochs=t["num_train_epochs"],
        per_device_train_batch_size=t["per_device_train_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        per_device_eval_batch_size=t["per_device_eval_batch_size"],
        label_smoothing_factor=t["label_smoothing_factor"],
        fp16=t["fp16"] and torch.cuda.is_available(),
        predict_with_generate=t["predict_with_generate"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=t["load_best_model_at_end"],
        metric_for_best_model=t["metric_for_best_model"],
        greater_is_better=t["greater_is_better"],
        generation_num_beams=cfg["generation"]["num_beams"],
        # mBART-50 is 610M parameters with a 250k-token embedding. AdamW keeps two fp32 moments
        # per parameter (~4.9GB) which does not fit on a 15GB T4 alongside the model, gradients
        # and activations — it OOMs allocating exp_avg_sq. Adafactor factorises the second moment
        # and is the standard optimiser for mBART fine-tuning; gradient checkpointing recovers the
        # activation memory. Both are config-driven so the thesis can state what was actually run.
        optim=t.get("optim", "adamw_torch"),
        gradient_checkpointing=t.get("gradient_checkpointing", False),
        save_total_limit=t.get("save_total_limit", 1),
        # Kaggle's log store truncates an over-long single line, and a tqdm bar is exactly that:
        # one \r-delimited line that never ends until the loop does. That is why two runs looked
        # "frozen mid-progress-bar" when they were in fact still executing. Emit discrete,
        # newline-terminated log lines instead so progress is actually observable.
        disable_tqdm=True,
        logging_strategy="steps",
        logging_steps=t.get("logging_steps", 25),
        report_to=[],
    )

    trainer = Seq2SeqTrainer(
        model=model, args=targs,
        train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tok, model=model),
        processing_class=tok,
    )
    # Force Nepali as the first generated token. This MUST live on generation_config, not config:
    # save_pretrained() raises "Some generation parameters are set in the model config" when a
    # generation parameter is set on model.config, and save_strategy="epoch" means that fires at
    # the first checkpoint save - i.e. after a full epoch of training has already been paid for.
    # Same trap as train_whisper.py's forced_decoder_ids/suppress_tokens.
    model.generation_config.forced_bos_token_id = tok.lang_code_to_id[cfg["tgt_lang"]]

    steps = (len(train_ds) // (t["per_device_train_batch_size"] * t["gradient_accumulation_steps"])
             ) * t["num_train_epochs"]
    print(f"Starting training: ~{int(steps)} optimizer steps, logging every "
          f"{t.get('logging_steps', 25)}.", flush=True)
    trainer.train()
    print("Training finished.", flush=True)
    trainer.save_model(cfg["output_dir"])
    tok.save_pretrained(cfg["output_dir"])
    save_config_copy(cfg, cfg["output_dir"])
    print(f"Saved fine-tuned mBART-50 to {cfg['output_dir']}")


if __name__ == "__main__":
    main()
