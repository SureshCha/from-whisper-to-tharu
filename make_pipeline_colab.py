"""Generate tharu_pipeline_colab_h3.ipynb — the final GPU run.

Covers the three things still missing after H1 and H2 landed:

  1. Zero-shot baselines (Whisper + mBART). Never measured, yet Tables 5.1/5.2 have baseline rows
     and 1.5.1 frames the transfer-learning argument as fine-tuned vs zero-shot. Inference only.
  2. End-to-end pipeline over the test split -> results/predictions/pipeline_test.jsonl and
     results/metrics/pipeline.json, which feed 5.1.3 and Table 5.3.
  3. Checkpoints saved to Drive. The ASR notebook omitted this, which is why the Whisper weights
     from that run no longer exist.

Checkpoint-aware: each model is restored from Drive if present and only trained if it is not, so
re-running costs minutes rather than an hour.

Every code cell is ast.parse()'d at build time.
"""
import ast
import json

CODE = []


def md(txt):
    return {"cell_type": "markdown", "metadata": {}, "source": txt.splitlines(keepends=True)}


def code(txt):
    ast.parse(txt)
    CODE.append(txt)
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": txt.splitlines(keepends=True)}


cells = []

cells.append(md("""# Tharu — zero-shot baselines + end-to-end pipeline (final run)

H1 and H2 are measured. This run closes the remaining gaps:

1. **Zero-shot baselines** for Whisper and mBART — inference only, no training. Without them
   Table 5.1's *Relative Improvement* column has nothing to compare against, and §1.5.1's claim
   that fine-tuning adds value over the stock multilingual model is unevidenced.
2. **End-to-end pipeline** over the 68-utterance test split → `results/predictions/pipeline_test.jsonl`
   (transcript, translation, confidence, band) and `results/metrics/pipeline.json`. Feeds §5.1.3
   and Table 5.3, and produces the model output H3 rating needs.
3. **Checkpoints saved to Drive** — omitted last time, which is why the Whisper weights are gone.

**Checkpoint-aware:** each model is restored from Drive if it is there, and trained only if it is
not. Best case ~25 min, worst case ~85 min.

Set **Runtime → Change runtime type → T4 GPU** first, then run top to bottom."""))

cells.append(md("## 0. GPU check"))
cells.append(code(
    'import subprocess\n'
    'out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",\n'
    '                      "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()\n'
    'print(out or "NO GPU - set Runtime > Change runtime type > T4 GPU")\n'
))

cells.append(md("## 1. Environment"))
cells.append(code(
    'import os\n'
    'os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"   # 1.2MB single-line bar hides later output\n'
    'os.environ["TOKENIZERS_PARALLELISM"] = "false"\n'
    'os.environ["PYTHONUNBUFFERED"] = "1"\n'
    'os.environ["CUDA_VISIBLE_DEVICES"] = "0"\n'
    'print("env set")\n'
))

cells.append(md("""## 2. Dependencies

Derived from what the code actually imports. `evaluate` and `sacrebleu` are easy to omit and each
kills the run partway through, so every package is import-verified before any GPU time is spent."""))
cells.append(code(
    'import subprocess, sys\n'
    'subprocess.run([sys.executable, "-m", "pip", "install", "-q",\n'
    '                "transformers>=4.46", "datasets>=2.20", "evaluate", "sacrebleu",\n'
    '                "jiwer", "librosa", "soundfile", "accelerate", "pyyaml"], check=True)\n'
    '\n'
    'import importlib\n'
    'for m in ["transformers", "datasets", "evaluate", "sacrebleu", "jiwer",\n'
    '          "librosa", "soundfile", "yaml", "torch", "matplotlib"]:\n'
    '    importlib.import_module(m)\n'
    '    print("  ok  " + m)\n'
    '\n'
    'import inspect, transformers\n'
    'from transformers import Seq2SeqTrainer\n'
    'print("transformers", transformers.__version__)\n'
    'assert "processing_class" in inspect.signature(Seq2SeqTrainer.__init__).parameters, (\n'
    '    "transformers too old - restart runtime and rerun this cell")\n'
    'print("deps OK")\n'
))

cells.append(md("""## 3. Mount Drive — required for this run

Not optional here: this notebook both **restores** checkpoints from Drive and **saves** them back.
Without it every model is retrained from scratch and lost again when the session ends."""))
cells.append(code(
    'from pathlib import Path\n'
    'from google.colab import drive\n'
    '\n'
    'drive.mount("/content/drive")\n'
    'DRIVE_OUT = Path("/content/drive/MyDrive/tharu_results")\n'
    'DRIVE_OUT.mkdir(parents=True, exist_ok=True)\n'
    'print("Drive:", DRIVE_OUT)\n'
    'for p in sorted(DRIVE_OUT.iterdir()):\n'
    '    kind = "dir " if p.is_dir() else "file"\n'
    '    print("  {} {}".format(kind, p.name))\n'
))

cells.append(md("""## 4. Upload code + data

Upload **both** zips (Ctrl-click to select both):

- `tharu-pipeline-code.zip`
- `tharu-asr-data.zip` — audio + manifests; also contains `data/parallel/` for the MT side"""))
cells.append(code(
    'import os, sys, zipfile\n'
    'from pathlib import Path\n'
    'from google.colab import files\n'
    '\n'
    'REPO = Path("/content/tharu-pipeline")\n'
    'REPO.mkdir(parents=True, exist_ok=True)\n'
    '\n'
    'for fname in files.upload():\n'
    '    if fname.endswith(".zip"):\n'
    '        with zipfile.ZipFile(fname) as zf:\n'
    '            zf.extractall(REPO)\n'
    '        print("extracted", fname)\n'
    '\n'
    'os.chdir(REPO)\n'
    'if str(REPO) not in sys.path:\n'
    '    sys.path.insert(0, str(REPO))\n'
    '\n'
    'have_code = (REPO / "src/common/manifest.py").exists() and (REPO / "configs").is_dir()\n'
    'have_audio = (REPO / "data/manifests_realonly/test.jsonl").exists()\n'
    'have_mt = (REPO / "data/parallel/tharu_nepali.tsv").exists()\n'
    'print("code      :", "OK" if have_code else "MISSING - upload tharu-pipeline-code.zip")\n'
    'print("audio+mans:", "OK" if have_audio else "MISSING - upload tharu-asr-data.zip")\n'
    'print("MT corpus :", "OK" if have_mt else "MISSING - also upload tharu-mt-corpus.zip")\n'
    'assert have_code and have_audio, "re-run this cell and select the missing zip"\n'
    'if not have_mt:\n'
    '    print("\\nNOTE: MT steps will fail without data/parallel/tharu_nepali.tsv.")\n'
))

cells.append(md("## 5. Runner"))
cells.append(code(
    'import shutil, subprocess, sys, time\n'
    'from pathlib import Path\n'
    '\n'
    'STEPS = []\n'
    '\n'
    '\n'
    'def run_step(name, args, optional=False):\n'
    '    print("=" * 70, flush=True)\n'
    '    print(("OPTIONAL " if optional else "") + name, flush=True)\n'
    '    print("=" * 70, flush=True)\n'
    '    t0 = time.time()\n'
    '    # Capture and re-print: Colab\'s ipykernel swaps sys.stdout at the Python level only, so a\n'
    '    # child writing to fd 1/2 never reaches the cell - including its traceback.\n'
    '    proc = subprocess.Popen([sys.executable, "-u", "-m"] + args, cwd=str(Path.cwd()),\n'
    '                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,\n'
    '                            text=True, bufsize=1)\n'
    '    for line in proc.stdout:\n'
    '        print(line, end="", flush=True)\n'
    '    rc = proc.wait()\n'
    '    mins = (time.time() - t0) / 60\n'
    '    ok = rc == 0\n'
    '    STEPS.append((name, ok, optional, mins))\n'
    '    print(("  OK  " if ok else "  FAILED  ") + name + "   ({:.1f} min)".format(mins), flush=True)\n'
    '    if not ok and not optional:\n'
    '        raise RuntimeError(name + " failed with exit code " + str(rc))\n'
    '    return ok\n'
    '\n'
    '\n'
    'def snapshot(label):\n'
    '    subprocess.run([sys.executable, "-u", "-m", "src.eval.aggregate"], cwd=str(Path.cwd()))\n'
    '    if not Path("results").exists():\n'
    '        return\n'
    '    shutil.make_archive("/content/tharu_final_results", "zip", "results")\n'
    '    shutil.copy("/content/tharu_final_results.zip", DRIVE_OUT / "tharu_final_results.zip")\n'
    '    for sub in ("metrics", "predictions"):\n'
    '        for p in Path("results", sub).glob("*"):\n'
    '            if p.is_file():\n'
    '                shutil.copy(p, DRIVE_OUT / p.name)\n'
    '    print("  snapshot + Drive mirror after " + label, flush=True)\n'
    '\n'
    '\n'
    'def restore(name, dest):\n'
    '    """Copy a checkpoint back from Drive. Returns True if the model is now on disk."""\n'
    '    dest = Path(dest)\n'
    '    if (dest / "config.json").exists():\n'
    '        print("already present:", dest)\n'
    '        return True\n'
    '    src = DRIVE_OUT / name\n'
    '    if (src / "config.json").exists():\n'
    '        dest.parent.mkdir(parents=True, exist_ok=True)\n'
    '        shutil.copytree(src, dest, dirs_exist_ok=True)\n'
    '        print("restored from Drive:", src, "->", dest)\n'
    '        return True\n'
    '    print("not in Drive, will train:", name)\n'
    '    return False\n'
    '\n'
    '\n'
    'def persist(name, srcdir):\n'
    '    """Save a checkpoint to Drive so the next session does not retrain it."""\n'
    '    srcdir = Path(srcdir)\n'
    '    if not (srcdir / "config.json").exists():\n'
    '        print("nothing to persist at", srcdir)\n'
    '        return\n'
    '    mb = sum(f.stat().st_size for f in srcdir.rglob("*") if f.is_file()) / 1e6\n'
    '    print("saving {:.0f} MB to Drive...".format(mb), flush=True)\n'
    '    shutil.copytree(srcdir, DRIVE_OUT / name, dirs_exist_ok=True)\n'
    '    print("saved:", DRIVE_OUT / name)\n'
    '\n'
    '\n'
    'print("runner ready")\n'
))

cells.append(md("""## 6. Zero-shot baselines — inference only, no training

These use `configs/*_zeroshot.yaml`, whose `output_dir` is a Hugging Face hub id rather than a
checkpoint directory. **Never pass those configs to a training script** — that would write
fine-tuned weights into a directory named after the hub model and the row would quietly stop being
a baseline.

Expect poor numbers: neither model has seen Tharu. That is the point — it is what the fine-tuned
rows are measured against."""))
cells.append(code(
    'run_step("Zero-shot Whisper",\n'
    '         ["src.asr.evaluate_asr", "--config", "configs/whisper_small_zeroshot.yaml",\n'
    '          "--split", "test"])\n'
    'snapshot("zero-shot Whisper")\n'
))
cells.append(code(
    'run_step("Zero-shot mBART",\n'
    '         ["src.mt.evaluate_mt", "--config", "configs/mbart50_zeroshot.yaml",\n'
    '          "--split", "test"], optional=True)\n'
    'snapshot("zero-shot mBART")\n'
))

cells.append(md("""## 7. Restore or train the fine-tuned models

The end-to-end pipeline needs both an ASR and an MT checkpoint in this one session. Each is
restored from Drive if it is there and trained only if it is not."""))
cells.append(code(
    'ASR_DIR = "checkpoints/whisper-tharu-small-realonly"\n'
    'MT_DIR = "checkpoints/mbart-tharu-nepali"\n'
    '\n'
    'if not restore("whisper-tharu-small-realonly", ASR_DIR):\n'
    '    run_step("Train Whisper realonly",\n'
    '             ["src.asr.train_whisper", "--config", "configs/whisper_small_realonly.yaml"])\n'
    '    run_step("Evaluate Whisper realonly",\n'
    '             ["src.asr.evaluate_asr", "--config", "configs/whisper_small_realonly.yaml",\n'
    '              "--split", "test"])\n'
    '    snapshot("Whisper realonly")\n'
    'persist("whisper-tharu-small-realonly", ASR_DIR)\n'
))
cells.append(code(
    'if not restore("mbart-tharu-nepali", MT_DIR):\n'
    '    run_step("Train mBART Tharu->Nepali",\n'
    '             ["src.mt.train_mbart", "--config", "configs/mbart50.yaml"])\n'
    '    run_step("Evaluate MT Tharu->Nepali",\n'
    '             ["src.mt.evaluate_mt", "--config", "configs/mbart50.yaml", "--split", "test"])\n'
    '    snapshot("mBART")\n'
    'persist("mbart-tharu-nepali", MT_DIR)\n'
))

cells.append(md("""## 8. End-to-end pipeline — H3 inputs

Runs ASR → MT → confidence over the 68 test utterances, writing one row per utterance to
`results/predictions/pipeline_test.jsonl`. Given WER 97.9% and BLEU 0.04 the output will be poor;
that is itself the finding (error propagation through the cascade), and it is the material the
adequacy rating needs."""))
cells.append(code(
    'run_step("End-to-end pipeline",\n'
    '         ["src.pipeline.run_pipeline", "--config", "configs/pipeline.yaml", "--split", "test"])\n'
    'snapshot("pipeline")\n'
))

cells.append(md("## 9. Inspect the pipeline output"))
cells.append(code(
    'import json\n'
    'from pathlib import Path\n'
    '\n'
    'p = Path("results/predictions/pipeline_test.jsonl")\n'
    'if p.exists():\n'
    '    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]\n'
    '    print("utterances:", len(rows))\n'
    '    empty = sum(1 for r in rows if not (r.get("translation") or "").strip())\n'
    '    print("empty translations:", empty, "/", len(rows))\n'
    '    conf = [r["confidence"] for r in rows if isinstance(r.get("confidence"), (int, float))]\n'
    '    if conf:\n'
    '        print("mean confidence: {:.3f}".format(sum(conf) / len(conf)))\n'
    '    print("")\n'
    '    for r in rows[:3]:\n'
    '        print("  id        :", r.get("utterance_id"))\n'
    '        print("  transcript:", (r.get("transcript") or "")[:90])\n'
    '        print("  translation:", (r.get("translation") or "")[:90])\n'
    '        print("  reference :", (r.get("reference_nepali") or "")[:90])\n'
    '        print("  confidence:", r.get("confidence"), r.get("band"))\n'
    '        print("")\n'
    'else:\n'
    '    print("pipeline_test.jsonl missing - the pipeline step did not complete")\n'
))

cells.append(md("## 10. Final tables"))
cells.append(code(
    'from pathlib import Path\n'
    '\n'
    'for name in ["table_5_1_asr.csv", "table_5_2_mt.csv", "table_5_3_adequacy.csv",\n'
    '             "table_5_4_by_dialect.csv", "table_5_5_ablation.csv"]:\n'
    '    p = Path("results/tables") / name\n'
    '    print("---", name, "---")\n'
    '    print(p.read_text(encoding="utf-8-sig") if p.exists() else "(missing)")\n'
    '\n'
    'print("=== RUN SUMMARY ===")\n'
    'for nm, ok, optional, mins in STEPS:\n'
    '    print("  {:<8}{:>6.1f} min  {}".format("ok" if ok else "FAILED", mins, nm))\n'
))

cells.append(md("## 11. Download"))
cells.append(code(
    'from pathlib import Path\n'
    'from google.colab import files\n'
    '\n'
    'if Path("/content/tharu_final_results.zip").exists():\n'
    '    files.download("/content/tharu_final_results.zip")\n'
    'else:\n'
    '    print("nothing to download - no stage completed")\n'
))

notebook = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

OUT = "tharu_pipeline_colab_h3.ipynb"
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(notebook, fh, ensure_ascii=False, indent=1)

print("wrote {} — {} cells ({} code, all parsed OK)".format(OUT, len(cells), len(CODE)))
