"""HuggingFace compute_metrics factory for Whisper (WER during training). Train-time only."""
from __future__ import annotations

from typing import Any, Callable


def build_wer_metric_fn(processor: Any) -> Callable:
    import evaluate  # type: ignore

    wer_metric = evaluate.load("wer")

    def compute_metrics(pred) -> dict:
        pred_ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        return {"wer": 100.0 * wer_metric.compute(predictions=pred_str, references=label_str)}

    return compute_metrics
