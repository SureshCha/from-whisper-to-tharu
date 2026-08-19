"""End-to-end smoke test of the corpus-independent logic — runs without a GPU, audio, or the
ML stack. Exercises:

  1. speaker-independent, dialect-stratified partitioning (no speaker leak)   §3.3.2
  2. composite confidence scoring (monotonicity + bounds)                     §4.5.1
  3. pure-python WER/CER fallback                                             §3.4
  4. MT corpus deterministic hash-split                                       §4.4
  5. the full table/figure aggregation on tiny synthetic metric JSON         Ch 5

Run:  python -m tests.smoke_test
Exits non-zero on any failure.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from src.common.manifest import Utterance, write_manifest, read_manifest, assert_speaker_independent
from src.common.partition import partition_speaker_independent
from src.common.confidence import composite_confidence, confidence_band, ConfidenceWeights
from src.common.textmetrics import wer, cer
from src.mt.corpus import load_pairs, by_split


def _make_records(n_speakers=12, per=4):
    dialects = ["chitwan", "dangaura", "kathariya"]
    sources = ["broadcast", "youtube", "archive", "volunteer", "cultural_event"]
    recs = []
    for s in range(n_speakers):
        for k in range(per):
            recs.append(Utterance(
                utterance_id=f"u{s}_{k}",
                audio_path=f"/tmp/u{s}_{k}.wav",
                text="राम घर जान्छ",
                speaker_id=f"spk{s}",
                dialect=dialects[s % 3],
                source_type=sources[(s + k) % 5],
                duration_s=5.0 + k,
                reviewed=True,
            ))
    return recs


def test_partition_speaker_independent():
    recs = _make_records()
    train, val, test = partition_speaker_independent(recs, test_frac=0.2, val_frac=0.1, seed=42)
    assert_speaker_independent(train, val, test)  # raises if violated
    assert len(train) + len(val) + len(test) == len(recs), "utterances lost in split"
    assert len(test) > 0 and len(train) > 0, "empty split"
    # determinism
    t2, v2, te2 = partition_speaker_independent(recs, test_frac=0.2, val_frac=0.1, seed=42)
    assert {u.utterance_id for u in test} == {u.utterance_id for u in te2}, "split not deterministic"
    print("[ok] speaker-independent partition: no leak, deterministic, lossless")


def test_manifest_roundtrip():
    recs = _make_records(3, 2)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.jsonl"
        write_manifest(recs, p)
        back = read_manifest(p)
        assert len(back) == len(recs) and back[0].text == recs[0].text
    print("[ok] manifest round-trip preserves unicode transcripts")


def test_confidence():
    w = ConfidenceWeights(0.5, 0.5)
    assert composite_confidence(0.0, 0.9, w) < composite_confidence(0.9, 0.9, w), "not monotonic"
    assert 0.0 <= composite_confidence(0.3, 0.7, w) <= 1.0, "out of bounds"
    # geometric mean: a near-zero stage should drag the composite low
    assert composite_confidence(0.01, 0.99, w) < 0.2, "low stage should dominate"
    assert confidence_band(0.9) == "high" and confidence_band(0.1) == "low"
    print("[ok] composite confidence: bounded, monotonic, low-stage dominant")


def test_text_metrics():
    assert wer(["राम घर जान्छ"], ["राम घर जान्छ"]) == 0.0, "identical WER != 0"
    assert wer(["a b c d"], ["a b x d"]) == 0.25, "one substitution of four != 0.25"
    assert cer(["abcd"], ["abcd"]) == 0.0
    print("[ok] WER/CER pure-python fallback correct")


def test_mt_split():
    with tempfile.TemporaryDirectory() as d:
        tsv = Path(d) / "p.tsv"
        tsv.write_text("\n".join(f"थारू{i}\tनेपाली{i}" for i in range(200)), encoding="utf-8")
        pairs = load_pairs(tsv)
        splits = by_split(pairs)
        assert sum(len(v) for v in splits.values()) == 200
        assert len(splits["train"]) > len(splits["test"]) > 0, "implausible split sizes"
    print("[ok] MT corpus deterministic hash-split")


def test_mt_direction():
    """Direction parsing, column swapping, and split stability across directions."""
    from src.mt.corpus import parse_direction, direction_is_reversed

    assert direction_is_reversed("nepali_to_tharu") is True
    assert direction_is_reversed("english_to_tharu") is True
    assert direction_is_reversed("tharu_to_nepali") is False
    assert direction_is_reversed("tharu_to_english") is False
    assert parse_direction("tharu_to_nepali") == ("tharu", "nepali")

    # Malformed / non-Tharu directions must fail loudly, not silently train backwards.
    for bad in ["tharu_nepali", "tharu_to_", "_to_tharu", "nepali_to_english", "tharu_to_tharu"]:
        try:
            parse_direction(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"parse_direction({bad!r}) should have raised ValueError")

    with tempfile.TemporaryDirectory() as d:
        tsv = Path(d) / "p.tsv"
        tsv.write_text("\n".join(f"थारू{i}\tनेपाली{i}" for i in range(200)), encoding="utf-8")

        fwd = load_pairs(tsv, reverse=False)
        rev = load_pairs(tsv, reverse=True)

        # Orientation actually swaps, and the Tharu side is tracked in both directions.
        assert fwd[0].source.startswith("थारू") and fwd[0].target.startswith("नेपाली"), "forward wrong"
        assert rev[0].source.startswith("नेपाली") and rev[0].target.startswith("थारू"), "reverse wrong"
        assert fwd[0].tharu == rev[0].tharu == fwd[0].source, "tharu side not tracked"

        # THE KEY INVARIANT: a pair lands in the same split in both directions, so it can never be
        # in forward-test and reverse-train simultaneously.
        fwd_split = {p.tharu: p.split for p in fwd}
        rev_split = {p.tharu: p.split for p in rev}
        assert fwd_split == rev_split, "split assignment differs between directions (contamination risk)"
    print("[ok] MT direction: parse/validate, column swap, split stable across directions")


def test_aggregation():
    """Write tiny synthetic metric JSON and confirm aggregate.py emits all tables + the figure."""
    import src.eval.aggregate as agg

    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        metrics = d / "results" / "metrics"
        metrics.mkdir(parents=True)
        (metrics / "asr_whisper_small.json").write_text(json.dumps({
            "model": "whisper-small", "aggregate": {"wer": 36.2, "cer": 15.8},
            "by_dialect": {
                "chitwan": {"n": 50, "wer": 31.4, "cer": 13.0},
                "dangaura": {"n": 40, "wer": 35.8, "cer": 15.1},
                "kathariya": {"n": 20, "wer": 42.1, "cer": 18.3},
            },
            "by_source_type": {},
        }), encoding="utf-8")
        # Both arms of the TTS-augmentation ablation (Table 5.1 rows + Table 5.5).
        for arm, w, c in [("realonly", 41.0, 18.0), ("augmented", 37.5, 16.4)]:
            (metrics / f"asr_whisper_small_{arm}.json").write_text(json.dumps({
                "model": f"whisper-small-{arm}", "n_utterances": 68,
                "aggregate": {"wer": w, "cer": c},
                "by_dialect": {"kathariya": {"n": 68, "wer": w, "cer": c}},
                "by_source_type": {},
            }), encoding="utf-8")
        (metrics / "asr_mms.json").write_text(json.dumps({
            "model": "mms", "aggregate": {"wer": 38.7, "cer": 16.9},
            "by_dialect": {}, "by_source_type": {},
        }), encoding="utf-8")
        # Zero-shot baselines: the counterfactual the "Relative Improvement" column is measured
        # against, and the row that makes "transfer learning worked" falsifiable (§1.5.1).
        (metrics / "asr_whisper_small_zeroshot.json").write_text(json.dumps({
            "model": "whisper-small-zeroshot", "n_utterances": 68,
            "aggregate": {"wer": 82.0, "cer": 40.0},
            "by_dialect": {}, "by_source_type": {},
        }), encoding="utf-8")
        (metrics / "mt_mbart50_zeroshot.json").write_text(json.dumps({
            "model": "mbart-50-zeroshot", "fine_tuned": {"bleu": 1.2, "chrf": 9.9},
        }), encoding="utf-8")
        (metrics / "mt_mbart50.json").write_text(json.dumps({
            "model": "mbart-50", "fine_tuned": {"bleu": 12.8, "chrf": 34.5},
        }), encoding="utf-8")
        (metrics / "pipeline.json").write_text(json.dumps({
            "human_adequacy": {"n_rated": 100, "mean": 3.4,
                               "frac_above_threshold": 0.64, "threshold": 3.0},
        }), encoding="utf-8")

        # redirect aggregate's output roots into the temp dir
        agg.TABLES = str(d / "results" / "tables")
        agg.FIGURES = str(d / "results" / "figures")
        parsed = agg.table_5_1_asr(str(metrics))
        agg.table_5_2_mt(str(metrics))
        agg.table_5_3_adequacy(str(metrics))
        agg.table_5_5_ablation(parsed)
        wbd = agg.table_5_4_by_dialect(parsed)
        agg.figure_5_1(wbd)

        tables = d / "results" / "tables"
        for name in ["table_5_1_asr.csv", "table_5_2_mt.csv", "table_5_3_adequacy.csv",
                     "table_5_4_by_dialect.csv", "table_5_5_ablation.csv"]:
            assert (tables / name).exists(), f"missing {name}"
        content = (tables / "table_5_1_asr.csv").read_text(encoding="utf-8")
        assert "36.2" in content and "< 40" in content, "Table 5.1 content wrong"
        assert "41.0" in content and "37.5" in content, "Table 5.1 missing an ablation arm"
        assert "82.0" in content, "Table 5.1 missing the zero-shot baseline row"
        assert "NOT YET MEASURED" not in content, "synthetic run should be fully populated"
        # Relative improvement is signed: 82.0 -> 41.0 is +50.0%, 82.0 -> 37.5 is +54.3%. A run
        # that is WORSE than zero-shot must report a negative, not be silently hidden.
        assert "+50.0% WER reduction" in content, "Table 5.1 relative-improvement maths wrong"
        assert "Relative Improvement" in content, "Table 5.1 missing the fourth column"

        mt = (tables / "table_5_2_mt.csv").read_text(encoding="utf-8")
        assert "1.2" in mt and "12.8" in mt, "Table 5.2 needs both zero-shot and fine-tuned rows"
        assert "Sentence Pairs (training)" in mt, "Table 5.2 missing the fourth column"
        assert "0 (zero-shot)" in mt, "Table 5.2 zero-shot row should declare 0 training pairs"

        ablation = (tables / "table_5_5_ablation.csv").read_text(encoding="utf-8")
        assert "41.0" in ablation and "37.5" in ablation, "Table 5.5 missing an arm"
        assert "-3.5" in ablation, "Table 5.5 delta wrong (expected 37.5 - 41.0 = -3.5)"
        assert "NOT YET MEASURED" not in ablation, "Table 5.5 should be fully populated"

        # `primary_arm` must select which run drives the dialect breakdown.
        assert agg.table_5_1_asr(str(metrics), "augmented")["whisper"]["model"].endswith("augmented")
        fig = d / "results" / "figures" / "figure_5_1_dialect_wer.png"
        try:
            import matplotlib  # noqa: F401
            assert fig.exists() and fig.stat().st_size > 0, "figure not written"
            print("[ok] aggregation: tables 5.1-5.4 + figure 5.1 generated")
        except ImportError:
            print("[ok] aggregation: tables 5.1-5.4 generated (matplotlib absent → figure skipped)")


def test_bootstrap_ci():
    """Bootstrap CI brackets the point estimate; paired test detects an obvious difference."""
    from src.common.stats import bootstrap_ci, paired_bootstrap_pvalue, wer_over

    refs = ["a b c d"] * 20
    good = ["a b c d"] * 20            # perfect → WER 0
    poor = ["x y z w"] * 20            # all wrong → WER 100
    pt, lo, hi = bootstrap_ci(len(refs), wer_over(refs, poor), n_resamples=200)
    assert lo <= pt <= hi, "CI does not bracket point estimate"
    assert abs(pt - 100.0) < 1e-6, "WER point estimate wrong"
    # a clearly better system vs a clearly worse one should be distinguishable
    p = paired_bootstrap_pvalue(len(refs), wer_over(refs, good), wer_over(refs, poor), n_resamples=200)
    assert p < 0.05, "paired bootstrap failed to detect an obvious difference"
    print("[ok] bootstrap CI brackets estimate; paired test detects difference")


def main() -> int:
    tests = [
        test_partition_speaker_independent,
        test_manifest_roundtrip,
        test_confidence,
        test_text_metrics,
        test_mt_split,
        test_mt_direction,
        test_bootstrap_ci,
        test_aggregation,
    ]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {t.__name__}: {exc!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} smoke tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
