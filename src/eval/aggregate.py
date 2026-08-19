"""Assemble Tables 5.1-5.4 and Figure 5.1 from the raw metric JSON files (thesis Chapter 5).

This is the ONLY place thesis numbers come from. It reads results/metrics/*.json (written by the
evaluation scripts) and emits:
  results/tables/table_5_1_asr.csv         (ASR WER/CER, incl. zero-shot baselines + MMS)
  results/tables/table_5_2_mt.csv          (MT BLEU/chrF, fine-tuned vs zero-shot)
  results/tables/table_5_3_adequacy.csv    (human adequacy summary, H3)
  results/tables/table_5_4_by_dialect.csv  (dialect-disaggregated WER, supports Figure 5.1)
  results/figures/figure_5_1_dialect_wer.png

Missing inputs are reported, not faked. A table for which no metrics exist yet is written with a
clear "NOT YET MEASURED" marker so it can never be mistaken for a real result.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Optional

METRICS = "results/metrics"
TABLES = "results/tables"
FIGURES = "results/figures"

NOT_MEASURED = "NOT YET MEASURED"


def _load(path: str | Path) -> Optional[dict]:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _fmt(x, nd=1):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else NOT_MEASURED


def _write_csv(path: str | Path, header, rows) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {p}")


def table_5_1_asr(metrics_dir: str, primary_arm: str = "realonly") -> Dict[str, dict]:
    """ASR performance (Table 5.1). Returns the parsed models for reuse by Figures/Table 5.4-5.5.

    Two Whisper arms are read, from the TTS-augmentation ablation:
      asr_whisper_small_realonly.json   control   — human-recorded speech only
      asr_whisper_small_augmented.json  treatment — plus filtered synthetic speech
    `asr_whisper_small.json` is still honoured as a legacy single-run fallback.

    `primary_arm` selects which run feeds the dialect breakdown (Table 5.4) and Figure 5.1 — the
    thesis reports one arm as its headline H1 result and the other as the ablation comparison.
    """
    md = Path(metrics_dir)
    zeroshot = _load(md / "asr_whisper_small_zeroshot.json")
    realonly = _load(md / "asr_whisper_small_realonly.json")
    augmented = _load(md / "asr_whisper_small_augmented.json")
    legacy = _load(md / "asr_whisper_small.json")
    mms = _load(md / "asr_mms.json")

    base_wer = (zeroshot or {}).get("aggregate", {}).get("wer")

    def improvement(wer):
        """WER reduction relative to the zero-shot baseline, as the thesis table reports it.

        Signed and explicit: fine-tuning made things worse in at least one arm, and a table that
        can only express improvement would hide that.
        """
        if not isinstance(wer, (int, float)) or not isinstance(base_wer, (int, float)):
            return NOT_MEASURED
        if base_wer == 0:
            return NOT_MEASURED
        pct = (base_wer - wer) / base_wer * 100.0
        return f"{pct:+.1f}% WER reduction vs zero-shot"

    rows = []
    for label, m, is_baseline in [
        ("Whisper-small (zero-shot baseline)", zeroshot, True),
        ("Whisper-small (fine-tuned; human speech only)", realonly, False),
        ("Whisper-small (fine-tuned; + TTS augmentation)", augmented, False),
        ("Whisper-small (fine-tuned; single-run legacy)", legacy, False),
        ("Meta MMS (language-adapter fine-tuning)", mms, False),
    ]:
        if m is None and label.endswith("legacy)"):
            continue                      # only show the legacy row if such a run exists
        agg = (m or {}).get("aggregate", {})
        # Flag the baseline explicitly rather than testing `m is zeroshot`: when neither run has
        # happened both are None, and `None is None` would mark every missing row as the baseline.
        rel = "—" if is_baseline else improvement(agg.get("wer"))
        rows.append([label, _fmt(agg.get("wer")), _fmt(agg.get("cer")), rel])
    rows.append(["Pre-registered H1 threshold", "< 40", "—", "—"])
    _write_csv(Path(TABLES) / "table_5_1_asr.csv",
               ["Model Configuration", "WER (%)", "CER (%)", "Relative Improvement"], rows)

    primary = {"realonly": realonly, "augmented": augmented}.get(primary_arm) or legacy
    return {"whisper": primary, "realonly": realonly, "augmented": augmented,
            "mms": mms, "primary_arm": primary_arm}


def table_5_5_ablation(parsed: Dict[str, dict]) -> None:
    """TTS-augmentation ablation (Table 5.5).

    Both arms share byte-identical val/test splits and hyperparameters, so the difference is
    attributable to the synthetic training rows alone. A negative result is still a result and is
    written out unchanged.
    """
    a = (parsed.get("realonly") or {}).get("aggregate", {})
    b = (parsed.get("augmented") or {}).get("aggregate", {})
    n_a = (parsed.get("realonly") or {}).get("n_utterances", NOT_MEASURED)
    n_b = (parsed.get("augmented") or {}).get("n_utterances", NOT_MEASURED)

    def delta(x, y):
        return f"{y - x:+.1f}" if isinstance(x, (int, float)) and isinstance(y, (int, float)) else NOT_MEASURED

    rows = [
        ["A — control (human speech only)", "115", str(n_a), _fmt(a.get("wer")), _fmt(a.get("cer"))],
        ["B — treatment (+ filtered synthetic)", "295", str(n_b), _fmt(b.get("wer")), _fmt(b.get("cer"))],
        ["Difference (B − A)", "—", "—", delta(a.get("wer"), b.get("wer")), delta(a.get("cer"), b.get("cer"))],
    ]
    _write_csv(Path(TABLES) / "table_5_5_ablation.csv",
               ["Arm", "Train utterances", "Test utterances", "WER (%)", "CER (%)"], rows)


def _n_training_pairs(corpus: str = "data/parallel/tharu_nepali.tsv") -> str:
    """Training-split size of the parallel corpus, counted rather than remembered.

    The thesis table previously carried a hard-coded 9,284, which stopped being true once the
    corpus was rebuilt (corrupt NFDIN glosses dropped, Chapter.pdf sentence pairs merged).
    """
    p = Path(corpus)
    if not p.exists():
        return NOT_MEASURED
    n = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) > 2 and cols[2] == "train":
            n += 1
    return f"{n:,}"


def table_5_2_mt(metrics_dir: str) -> None:
    md = Path(metrics_dir)
    zeroshot = _load(md / "mt_mbart50_zeroshot.json")
    m = _load(md / "mt_mbart50.json")
    zs = (zeroshot or {}).get("fine_tuned", {})   # same schema; the weights are what differ
    ft = (m or {}).get("fine_tuned", {})
    rows = [
        ["mBART-50 (zero-shot baseline)", _fmt(zs.get("bleu")), _fmt(zs.get("chrf")),
         "0 (zero-shot)"],
        ["mBART-50 (fine-tuned, Tharu->Nepali)", _fmt(ft.get("bleu")), _fmt(ft.get("chrf")),
         _n_training_pairs()],
        ["Pre-registered H2 threshold", "> 10", "—", "—"],
    ]
    _write_csv(Path(TABLES) / "table_5_2_mt.csv",
               ["Model Configuration", "BLEU", "chrF", "Sentence Pairs (training)"], rows)


def table_5_3_adequacy(metrics_dir: str) -> None:
    m = _load(Path(metrics_dir) / "pipeline.json")
    ad = (m or {}).get("human_adequacy", {})
    frac = ad.get("frac_above_threshold")
    rows = [
        ["Utterances rated", str(ad.get("n_rated", NOT_MEASURED))],
        ["Mean adequacy (1-5)", _fmt(ad.get("mean"), 2)],
        ["Threshold", _fmt(ad.get("threshold"), 1)],
        ["Fraction above threshold (H3)",
         f"{frac*100:.0f}%" if isinstance(frac, (int, float)) else NOT_MEASURED],
    ]
    _write_csv(Path(TABLES) / "table_5_3_adequacy.csv", ["Metric", "Value"], rows)


def table_5_4_by_dialect(parsed: Dict[str, dict]) -> Dict[str, float]:
    whisper = parsed.get("whisper") or {}
    by_dialect = whisper.get("by_dialect", {})
    rows = []
    wer_by_dialect: Dict[str, float] = {}
    for dialect in ["chitwan", "dangaura", "kathariya"]:
        d = by_dialect.get(dialect, {})
        wer = d.get("wer")
        if isinstance(wer, (int, float)):
            wer_by_dialect[dialect] = wer
        rows.append([dialect.capitalize(), _fmt(wer), _fmt(d.get("cer")), str(d.get("n", NOT_MEASURED))])
    _write_csv(Path(TABLES) / "table_5_4_by_dialect.csv",
               ["Dialect", "WER (%)", "CER (%)", "n utterances"], rows)
    return wer_by_dialect


def figure_5_1(wer_by_dialect: Dict[str, float]) -> None:
    out = Path(FIGURES) / "figure_5_1_dialect_wer.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not wer_by_dialect:
        print(f"skipped {out} — no dialect WER measured yet")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dialects = [d.capitalize() for d in wer_by_dialect]
    values = list(wer_by_dialect.values())
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bars = ax.bar(dialects, values, color="#1A2F5E")
    ax.axhline(40, color="#C0392B", linestyle="--", linewidth=1, label="H1 threshold (40%)")
    ax.set_ylabel("Word Error Rate (%)")
    ax.set_title("Figure 5.1 — Dialect-disaggregated WER (Whisper-small, fine-tuned)")
    ax.legend()
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate metrics into thesis tables/figures (Ch 5).")
    ap.add_argument("--metrics-dir", default=METRICS)
    ap.add_argument("--primary-arm", default="realonly", choices=["realonly", "augmented"],
                    help="which ablation arm supplies the headline dialect breakdown (Table 5.4 "
                         "and Figure 5.1). Must match whichever arm the thesis reports as H1.")
    args = ap.parse_args()

    parsed = table_5_1_asr(args.metrics_dir, args.primary_arm)
    table_5_2_mt(args.metrics_dir)
    table_5_3_adequacy(args.metrics_dir)
    table_5_5_ablation(parsed)
    wer_by_dialect = table_5_4_by_dialect(parsed)
    figure_5_1(wer_by_dialect)
    print(f"\nPrimary arm for Table 5.4 / Figure 5.1: {args.primary_arm}")
    print("Done. Any 'NOT YET MEASURED' cell means the corresponding experiment has not been run.")


if __name__ == "__main__":
    main()
