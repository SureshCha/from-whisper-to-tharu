"""Generate tharu_mbart_colab.ipynb — mBART Tharu->Nepali (H2) only.

Kaggle's weekly GPU allowance is spent (29h08m of 30h, resets 2026-08-22), so H2 moves to Colab.
This notebook deliberately does NOT re-run Whisper: H1 is already measured three times
(WER 175.1 / 176.2 / 176.1) and re-running it would burn an hour of GPU for a number we have.

Every code cell is ast.parse()'d here so a syntax error surfaces locally, not on the GPU.
"""
import ast
import json

CODE = []


def md(txt):
    return {"cell_type": "markdown", "metadata": {}, "source": txt.splitlines(keepends=True)}


def code(txt):
    ast.parse(txt)  # fail here, not after a 40-minute upload
    CODE.append(txt)
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": txt.splitlines(keepends=True)}


cells = []

cells.append(md("""# Tharu mBART Tharu→Nepali (H2) — Colab

**Why this notebook exists.** Kaggle's weekly GPU allowance is spent (29h08m of 30h, resets
2026-08-22), so H2 moves here. This runs **only** mBART Tharu→Nepali: train → evaluate →
aggregate. Whisper/H1 is deliberately **not** re-run — it is already measured three times
(WER 175.1 / 176.2 / 176.1), and re-running it would burn an hour of GPU for a number we have.

**Needs no audio.** mBART reads only `data/parallel/tharu_nepali.tsv` (456 KB), so the upload is
under 1 MB instead of 54 MB.

Before running: **Runtime → Change runtime type → T4 GPU**, then run the cells top to bottom."""))

cells.append(md("## 0. Check the GPU"))
cells.append(code(
    'import subprocess\n'
    'out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",\n'
    '                      "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()\n'
    'print(out or "NO GPU - set Runtime > Change runtime type > T4 GPU")\n'
))

cells.append(md("""## 1. Environment

`HF_HUB_DISABLE_PROGRESS_BARS` matters more than it looks. HuggingFace's weight-loading bar is a
single carriage-return-delimited line roughly 1.2 MB long for mBART-large-50, and hosted log
viewers truncate an over-long line — silently hiding every message printed after it. Two Kaggle
runs appeared frozen for hours purely because of that, when they had in fact moved on."""))
cells.append(code(
    'import os\n'
    'os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"\n'
    'os.environ["TOKENIZERS_PARALLELISM"] = "false"\n'
    'os.environ["PYTHONUNBUFFERED"] = "1"\n'
    'print("env set")\n'
))

cells.append(md("""## 2. Dependencies

The `transformers>=4.46` floor is deliberate, not cosmetic. `src/mt/train_mbart.py` passes
`processing_class=` to `Seq2SeqTrainer`, which only exists from 4.46 onward (the old `tokenizer=`
argument is gone entirely on 5.x). `pip install` does **not** upgrade an already-satisfying
version, so a looser floor would silently leave a 4.44/4.45 image in place and fail with a
`TypeError` only after the upload."""))
cells.append(code(
    'import subprocess, sys\n'
    'subprocess.run([sys.executable, "-m", "pip", "install", "-q",\n'
    '                "transformers>=4.46", "datasets>=2.20", "sacrebleu",\n'
    '                "sentencepiece", "accelerate", "pyyaml"], check=True)\n'
    'import transformers\n'
    'print("transformers", transformers.__version__)\n'
    'import inspect\n'
    'from transformers import Seq2SeqTrainer\n'
    'assert "processing_class" in inspect.signature(Seq2SeqTrainer.__init__).parameters, (\n'
    '    "transformers too old: Seq2SeqTrainer has no processing_class - restart runtime and rerun")\n'
    'print("deps OK")\n'
))

cells.append(md("""## 3. Mount Drive (recommended)

A free Colab session can disconnect mid-run. With Drive mounted, each finished stage is copied out
immediately, so a disconnect costs time but not results — the exact failure that lost a Kaggle
run earlier. Set `USE_DRIVE = False` only if you accept that risk."""))
cells.append(code(
    'USE_DRIVE = True\n'
    'DRIVE_OUT = None\n'
    'if USE_DRIVE:\n'
    '    from pathlib import Path\n'
    '    from google.colab import drive\n'
    '    drive.mount("/content/drive")\n'
    '    DRIVE_OUT = Path("/content/drive/MyDrive/tharu_results")\n'
    '    DRIVE_OUT.mkdir(parents=True, exist_ok=True)\n'
    '    print("results will be mirrored to:", DRIVE_OUT)\n'
    'else:\n'
    '    print("Drive disabled - results live only in this session")\n'
))

cells.append(md("""## 4. Upload code + MT corpus

Upload **both** zips at the prompt (Ctrl-click to select both):

- `tharu-pipeline-code.zip`
- `tharu-mt-corpus.zip`"""))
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
    'tsv = REPO / "data/parallel/tharu_nepali.tsv"\n'
    'assert tsv.exists(), "data/parallel/tharu_nepali.tsv missing - upload tharu-mt-corpus.zip"\n'
    'print("cwd    :", os.getcwd())\n'
    'print("corpus :", tsv.stat().st_size, "bytes")\n'
))

cells.append(md("""## 5. Verify the corpus

Guards the one thing that would invalidate H2 before a single GPU-second is spent: a corpus that
is all dictionary word-pairs measures lexical lookup, not translation."""))
cells.append(code(
    'from collections import Counter\n'
    'from pathlib import Path\n'
    '\n'
    'TAB = chr(9)\n'
    'lines = Path("data/parallel/tharu_nepali.tsv").read_text(encoding="utf-8").splitlines()\n'
    'rows = [l.split(TAB) for l in lines if l.strip()]\n'
    'prov = Counter(r[3] if len(r) > 3 else "unknown" for r in rows)\n'
    'splits = Counter(r[2] if len(r) > 2 else "unknown" for r in rows)\n'
    'sent = sum(v for k, v in prov.items() if not k.startswith("nfdin"))\n'
    '\n'
    'print("pairs:", len(rows))\n'
    'for k, v in sorted(prov.items(), key=lambda kv: -kv[1]):\n'
    '    print("   {:<24}{:>6}".format(k, v))\n'
    'print("splits:", dict(splits))\n'
    'print("sentence-level (non-dictionary):", sent)\n'
    'assert sent > 0, "corpus is 100% dictionary pairs - BLEU would measure lookup, not translation"\n'
))

cells.append(md("""## 6. Runner

Same contract as the Kaggle runner: a required failure stops at the real error instead of
cascading into missing-checkpoint noise, and results are persisted after every completed stage
rather than only at the end."""))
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
    '    rc = subprocess.run([sys.executable, "-u", "-m"] + args, cwd=str(Path.cwd())).returncode\n'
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
    '    """Aggregate and mirror out, so a disconnect never costs an already-finished stage."""\n'
    '    subprocess.run([sys.executable, "-u", "-m", "src.eval.aggregate"], cwd=str(Path.cwd()))\n'
    '    if not Path("results").exists():\n'
    '        return\n'
    '    shutil.make_archive("/content/tharu_results", "zip", "results")\n'
    '    print("  snapshot: /content/tharu_results.zip  (after " + label + ")", flush=True)\n'
    '    drive_out = globals().get("DRIVE_OUT")   # skipping the Drive cell must not NameError here\n'
    '    if drive_out is not None:\n'
    '        shutil.copy("/content/tharu_results.zip", drive_out / "tharu_results.zip")\n'
    '        for p in Path("results/metrics").glob("*.json"):\n'
    '            shutil.copy(p, drive_out / p.name)\n'
    '        print("  mirrored to Drive:", drive_out, flush=True)\n'
    '\n'
    '\n'
    'print("runner ready")\n'
))

cells.append(md("""## 7. Train mBART Tharu→Nepali  — H2, the required result

Expect roughly 1–2 hours on a T4. Progress appears as discrete `{'loss': ...}` lines every 25
optimizer steps rather than a progress bar, so training is distinguishable from stalling.

Note `predict_with_generate: false` in the config: the per-epoch validation pass used to run
beam-5 generation over the whole val set and then discard every hypothesis (no `compute_metrics`
is attached; model selection is on `eval_loss`). Reported BLEU/chrF are unaffected — they come
from step 8, which calls `model.generate` itself with beam 5."""))
cells.append(code(
    'run_step("Train mBART Tharu->Nepali",\n'
    '         ["src.mt.train_mbart", "--config", "configs/mbart50.yaml"])\n'
    'snapshot("train")\n'
))

cells.append(md("## 8. Evaluate — BLEU / chrF with 95% bootstrap CIs"))
cells.append(code(
    'run_step("Evaluate MT Tharu->Nepali",\n'
    '         ["src.mt.evaluate_mt", "--config", "configs/mbart50.yaml", "--split", "test"])\n'
    'snapshot("evaluate")\n'
))

cells.append(md("""## 8b. Save the trained model to Drive (optional, ~2.4 GB)

The metrics are what the thesis needs, and they are already safe. This cell is about the
**model itself**: `checkpoints/mbart-tharu-nepali` otherwise dies with the Colab VM, and it is
what `src/demo/app.py` loads via `configs/pipeline.yaml`'s `mt_model_dir`. Keep it if you want the
working demo or any re-evaluation later; skip it if Drive space is tight — nothing in Chapter 5
depends on it."""))
cells.append(code(
    'SAVE_CHECKPOINT = True\n'
    '\n'
    'import shutil\n'
    'from pathlib import Path\n'
    '\n'
    'ckpt = Path("checkpoints/mbart-tharu-nepali")\n'
    'drive_out = globals().get("DRIVE_OUT")\n'
    'if not SAVE_CHECKPOINT:\n'
    '    print("skipped by SAVE_CHECKPOINT = False")\n'
    'elif not ckpt.exists():\n'
    '    print("no checkpoint at", ckpt, "- training did not finish")\n'
    'elif drive_out is None:\n'
    '    print("Drive not mounted - cannot persist the checkpoint off-session")\n'
    'else:\n'
    '    mb = sum(f.stat().st_size for f in ckpt.rglob("*") if f.is_file()) / 1e6\n'
    '    print("copying {:.0f} MB to Drive - this takes a few minutes...".format(mb), flush=True)\n'
    '    shutil.copytree(ckpt, drive_out / "mbart-tharu-nepali", dirs_exist_ok=True)\n'
    '    print("saved to", drive_out / "mbart-tharu-nepali")\n'
))

cells.append(md("## 9. Results"))
cells.append(code(
    'import json\n'
    'from pathlib import Path\n'
    '\n'
    'metrics = Path("results/metrics/mt_mbart50.json")\n'
    'if metrics.exists():\n'
    '    print(json.dumps(json.loads(metrics.read_text(encoding="utf-8")),\n'
    '                     indent=2, ensure_ascii=False)[:2000])\n'
    'else:\n'
    '    print("results/metrics/mt_mbart50.json missing - evaluation did not complete")\n'
    '\n'
    'table = Path("results/tables/table_5_2_mt.csv")\n'
    'if table.exists():\n'
    '    print("")\n'
    '    print("--- Table 5.2 ---")\n'
    '    print(table.read_text(encoding="utf-8-sig"))\n'
    '\n'
    'print("")\n'
    'print("=== RUN SUMMARY ===")\n'
    'for name, ok, optional, mins in STEPS:\n'
    '    print("  {:<8}{:>6.1f} min  {}".format("ok" if ok else "FAILED", mins, name))\n'
))

cells.append(md("""## 10. Download

Already on Drive too, if you mounted it in step 3. Send `tharu_results.zip` back and the thesis
tables get filled from `results/metrics/*.json` — never hand-typed."""))
cells.append(code(
    'from pathlib import Path\n'
    'from google.colab import files\n'
    '\n'
    'if Path("/content/tharu_results.zip").exists():\n'
    '    files.download("/content/tharu_results.zip")\n'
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

OUT = "tharu_mbart_colab.ipynb"
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(notebook, fh, ensure_ascii=False, indent=1)

print("wrote {} — {} cells ({} code, all parsed OK)".format(OUT, len(cells), len(CODE)))
