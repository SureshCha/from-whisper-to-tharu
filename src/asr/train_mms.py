"""Fine-tune a Meta MMS language adapter for Tharu (thesis §2.3.3, §5.1.1 comparison point).

MMS keeps the wav2vec2 backbone frozen and trains a lightweight per-language adapter + CTC head.
Config in configs/mms.yaml. This is the Whisper-vs-MMS data point the thesis contributes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..common.config import load_config, save_config_copy
from ..common.seeding import seed_everything
from ..common.manifest import read_manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune MMS language adapter for Tharu ASR.")
    ap.add_argument("--config", default="configs/mms.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 42))

    import torch  # type: ignore
    import librosa  # type: ignore
    from datasets import Dataset  # type: ignore
    from transformers import (  # type: ignore
        AutoProcessor, Wav2Vec2ForCTC, TrainingArguments, Trainer,
    )

    processor = AutoProcessor.from_pretrained(cfg["base_model"])
    model = Wav2Vec2ForCTC.from_pretrained(
        cfg["base_model"], target_lang=cfg["adapter_target_lang"], ignore_mismatched_sizes=True
    )
    # initialise a fresh adapter for Tharu and train only it (§ MMS adapter protocol)
    model.init_adapter_layers()
    if cfg["train"].get("freeze_base", True):
        model.freeze_base_model()

    sr = 16000

    def to_features(records):
        def gen():
            for u in records:
                audio, _ = librosa.load(u.audio_path, sr=sr, mono=True)
                inputs = processor(audio, sampling_rate=sr).input_values[0]
                labels = processor.tokenizer(u.text).input_ids
                yield {"input_values": inputs, "labels": labels}
        return Dataset.from_generator(gen)

    manifest_dir = Path(cfg["manifest_dir"])
    train_ds = to_features(read_manifest(manifest_dir / "train.jsonl"))
    val_ds = to_features(read_manifest(manifest_dir / "val.jsonl"))

    t = cfg["train"]
    targs = TrainingArguments(
        output_dir=cfg["output_dir"],
        per_device_train_batch_size=t["per_device_train_batch_size"],
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        per_device_eval_batch_size=t["per_device_eval_batch_size"],
        learning_rate=t["learning_rate"],
        warmup_steps=t["warmup_steps"],
        num_train_epochs=t["num_train_epochs"],
        fp16=t["fp16"] and torch.cuda.is_available(),
        eval_strategy=t["eval_strategy"],
        # load_best_model_at_end requires save and eval strategies to MATCH. The default save
        # strategy is "steps", so an epoch-based eval_strategy raises ValueError unless this is
        # set explicitly. Default to mirroring eval_strategy.
        save_strategy=t.get("save_strategy", t["eval_strategy"]),
        # mms-1b-all is a 1-billion-parameter wav2vec2. Even with the base frozen, the forward
        # activations over 30s waveforms exhaust a 15GB T4. Checkpointing + batch 1 is what fits.
        gradient_checkpointing=t.get("gradient_checkpointing", False),
        save_total_limit=t.get("save_total_limit", 1),
        load_best_model_at_end=t["load_best_model_at_end"],
        metric_for_best_model=t["metric_for_best_model"],
        greater_is_better=t["greater_is_better"],
        report_to=[],
    )
    # CTC needs its two streams padded SEPARATELY: `input_values` are variable-length float
    # waveforms, `labels` are variable-length token ids. The default collator tries to make one
    # tensor out of the ragged label lists and fails with "inhomogeneous shape". Label padding is
    # masked to -100 so the CTC loss ignores it.
    def collate(features):
        batch = processor.feature_extractor.pad(
            [{"input_values": f["input_values"]} for f in features],
            padding=True, return_tensors="pt")
        labels_batch = processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features],
            padding=True, return_tensors="pt")
        batch["labels"] = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100)
        return batch

    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=collate,
                      processing_class=processor.feature_extractor)
    trainer.train()
    trainer.save_model(cfg["output_dir"])
    processor.save_pretrained(cfg["output_dir"])
    # persist only the small Tharu adapter for distribution
    model.save_pretrained(cfg["output_dir"])
    save_config_copy(cfg, cfg["output_dir"])
    print(f"Saved MMS Tharu adapter to {cfg['output_dir']}")


if __name__ == "__main__":
    main()
