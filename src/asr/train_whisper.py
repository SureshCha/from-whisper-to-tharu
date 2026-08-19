"""Fine-tune Whisper-small on the Tharu training partition (thesis §4.3.2).

All hyperparameters come from configs/whisper_small.yaml, which mirrors the thesis exactly:
AdamW, lr 1e-5, 500 warmup steps, 5000 max steps, effective batch 16 (8 x grad-accum 2),
fp16, SpecAugment, early stopping on validation WER.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..common.config import load_config, save_config_copy
from ..common.seeding import seed_everything
from ..common.manifest import read_manifest


def build_dataset(records, processor, sample_rate: int = 16000):
    import librosa  # type: ignore
    from datasets import Dataset  # type: ignore

    def gen():
        for u in records:
            audio, _ = librosa.load(u.audio_path, sr=sample_rate, mono=True)
            feats = processor.feature_extractor(audio, sampling_rate=sample_rate).input_features[0]
            labels = processor.tokenizer(u.text).input_ids
            yield {"input_features": feats, "labels": labels}

    return Dataset.from_generator(gen)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune Whisper-small for Tharu ASR (§4.3.2).")
    ap.add_argument("--config", default="configs/whisper_small.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 42))

    import torch  # type: ignore
    from transformers import (  # type: ignore
        WhisperProcessor, WhisperForConditionalGeneration,
        Seq2SeqTrainer, Seq2SeqTrainingArguments, EarlyStoppingCallback,
    )
    from .datacollator import DataCollatorSpeechSeq2SeqWithPadding
    from .metrics_hf import build_wer_metric_fn

    processor = WhisperProcessor.from_pretrained(cfg["base_model"], task=cfg["task"])
    model = WhisperForConditionalGeneration.from_pretrained(cfg["base_model"])
    # Tharu has no Whisper language code (§4.3.2), so no decoder prompt is forced and no tokens
    # are suppressed. These MUST be set on `generation_config`, not on `model.config`: since
    # transformers v4.4x, generation-controlling values left on model.config raise
    #   "You have modified the pretrained model configuration to control generation"
    # at the first evaluate() call — i.e. training runs fine and then dies at the first eval.
    model.generation_config.forced_decoder_ids = None
    model.generation_config.suppress_tokens = []
    model.generation_config.begin_suppress_tokens = None
    model.generation_config.language = None
    model.generation_config.task = cfg["task"]
    for stale in ("forced_decoder_ids", "suppress_tokens", "begin_suppress_tokens"):
        if hasattr(model.config, stale):
            setattr(model.config, stale, None)
    if cfg["augmentation"].get("spec_augment"):
        model.config.apply_spec_augment = True

    manifest_dir = Path(cfg["manifest_dir"])
    train_ds = build_dataset(read_manifest(manifest_dir / "train.jsonl"), processor)
    val_ds = build_dataset(read_manifest(manifest_dir / "val.jsonl"), processor)

    t = cfg["train"]
    training_args = Seq2SeqTrainingArguments(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=t["per_device_train_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        per_device_eval_batch_size=t["per_device_eval_batch_size"],
        learning_rate=t["learning_rate"],
        lr_scheduler_type=t["lr_scheduler"],
        warmup_steps=t["warmup_steps"],
        max_steps=t["max_steps"],
        fp16=t["fp16"] and torch.cuda.is_available(),
        eval_strategy=t["eval_strategy"],
        save_strategy=t.get("save_strategy", t["eval_strategy"]),
        eval_steps=t["eval_steps"],
        save_steps=t["save_steps"],
        # Trades compute for memory by recomputing activations in the backward pass. Needed to fit
        # whisper-small on a single 15GB T4 alongside AdamW's fp32 optimiser states.
        gradient_checkpointing=t.get("gradient_checkpointing", False),
        save_total_limit=t.get("save_total_limit", 2),   # Kaggle /kaggle/working is 20GB
        logging_steps=t["logging_steps"],
        predict_with_generate=t["predict_with_generate"],
        generation_max_length=t["generation_max_length"],
        metric_for_best_model=t["metric_for_best_model"],
        greater_is_better=t["greater_is_better"],
        load_best_model_at_end=t["load_best_model_at_end"],
        report_to=[],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorSpeechSeq2SeqWithPadding(
            processor, model.config.decoder_start_token_id
        ),
        compute_metrics=build_wer_metric_fn(processor),
        processing_class=processor.feature_extractor,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=t["early_stopping_patience"])],
    )

    trainer.train()
    trainer.save_model(cfg["output_dir"])
    processor.save_pretrained(cfg["output_dir"])
    save_config_copy(cfg, cfg["output_dir"])
    print(f"Saved fine-tuned Whisper-small to {cfg['output_dir']}")


if __name__ == "__main__":
    main()
