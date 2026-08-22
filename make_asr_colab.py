"""Generate tharu_asr_colab.ipynb — Whisper H1, BOTH ablation arms.

Why both arms: the `augmented` (treatment) arm has been trained several times on Kaggle, but the
`realonly` (control) arm never has. Table 5.5 is the ablation — it needs both, and the
control-vs-treatment comparison is the methodological contribution, not an optional extra.

Why re-run at all: no `results/metrics/asr_*.json` has ever been recovered from Kaggle. Only
log-printed values exist (WER 142.4 / 175.1 / 176.1 / 176.2 across runs), and CLAUDE.md forbids a
thesis number that did not come through `src/eval/aggregate.py` reading a real file.

Every code cell is ast.parse()'d here so a syntax error surfaces locally, not after a 55 MB upload.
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

cells.append(md("""# Tharu Whisper ASR (H1) — both ablation arms — Colab

Runs the **control** (`realonly`, 115 train utterances) and the **treatment**
(`augmented`, 295 = 115 real + 180 filtered synthetic) arms, evaluates each on the identical
68-utterance speaker-independent test split, and aggregates.

**Why re-run.** No `results/metrics/asr_*.json` was ever recovered from Kaggle — only numbers
printed to a log, and they varied across runs (WER 142.4 / 175.1 / 176.1 / 176.2). A thesis figure
has to come from a file through `src/eval/aggregate.py`, never from a log line.

**Why both arms.** The treatment arm has been trained repeatedly; the **control arm never has**.
Table 5.5 is the ablation and needs both — that comparison is the point, not an extra.

Fills Table 5.1, Table 5.4, Table 5.5 and Figure 5.1. Budget ~50 minutes of T4 time.
Set **Runtime → Change runtime type → T4 GPU** before starting."""))

cells.append(md("## 0. GPU check"))
cells.append(code(
    'import subprocess\n'
    'out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",\n'
    '                      "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()\n'
    'print(out or "NO GPU - set Runtime > Change runtime type > T4 GPU")\n'
))

cells.append(md("""## 1. Environment

`HF_HUB_DISABLE_PROGRESS_BARS` is not cosmetic: HuggingFace's weight-loading bar is one
carriage-return-delimited line, ~1.2 MB for a large model, and hosted log viewers truncate an
over-long line — hiding every message printed after it. That is exactly what made several Kaggle
runs look frozen when they had in fact crashed with a traceback nobody could see."""))
cells.append(code(
    'import os\n'
    'os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"\n'
    'os.environ["TOKENIZERS_PARALLELISM"] = "false"\n'
    'os.environ["PYTHONUNBUFFERED"] = "1"\n'
    'os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # never let Trainer wrap in DataParallel\n'
    'print("env set")\n'
))

cells.append(md("""## 2. Dependencies

The list is derived from what the ASR code path actually imports, not from memory — `evaluate`
(used by `src/asr/metrics_hf.py` for the WER metric) and `sacrebleu` (pulled in via
`src/eval/aggregate.py`) are easy to omit and each kills the run partway through. The cell
verifies every one of them imports before any GPU time is spent."""))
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

cells.append(md("""## 3. Mount Drive (recommended)

Each arm is mirrored out the moment it finishes, so losing the session after arm A costs time but
not arm A's result."""))
cells.append(code(
    'USE_DRIVE = True\n'
    'DRIVE_OUT = None\n'
    'if USE_DRIVE:\n'
    '    from pathlib import Path\n'
    '    from google.colab import drive\n'
    '    drive.mount("/content/drive")\n'
    '    DRIVE_OUT = Path("/content/drive/MyDrive/tharu_results")\n'
    '    DRIVE_OUT.mkdir(parents=True, exist_ok=True)\n'
    '    print("mirroring to:", DRIVE_OUT)\n'
    'else:\n'
    '    print("Drive disabled - results live only in this session")\n'
))

cells.append(md("""## 4. Upload

Upload **both** zips at the prompt (Ctrl-click to select both):

- `tharu-pipeline-code.zip`
- `tharu-asr-data.zip`  (~55 MB: 431 segment WAVs + both arms' manifests)"""))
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
    'print("cwd:", os.getcwd())\n'
    '\n'
    '# Check BOTH zips landed. Selecting only one is easy to do in the file picker, and without\n'
    '# this the run dies two cells later on "No module named \'src\'", which points at the wrong\n'
    '# thing entirely. Re-running this cell to add the missing zip is safe - it extracts into the\n'
    '# same directory, so anything already uploaded is kept.\n'
    'have_code = (REPO / "src/common/manifest.py").exists() and (REPO / "configs").is_dir()\n'
    'have_data = (REPO / "data/manifests_realonly/test.jsonl").exists()\n'
    'print("code (src/ + configs/):", "OK" if have_code else "MISSING - upload tharu-pipeline-code.zip")\n'
    'print("data (manifests + wav):", "OK" if have_data else "MISSING - upload tharu-asr-data.zip")\n'
    'assert have_code and have_data, "re-run this cell and select the missing zip"\n'
))

cells.append(md("""## 5. Verify the corpus

Checks the speaker-independence guarantee in code and confirms every referenced WAV is actually
present, before any GPU time is spent."""))
cells.append(code(
    'import json\n'
    'from pathlib import Path\n'
    'from src.common.manifest import read_manifest, assert_speaker_independent\n'
    '\n'
    'for arm in ["realonly", "augmented"]:\n'
    '    d = "data/manifests_{}".format(arm)\n'
    '    tr = read_manifest(d + "/train.jsonl")\n'
    '    va = read_manifest(d + "/val.jsonl")\n'
    '    te = read_manifest(d + "/test.jsonl")\n'
    '    assert_speaker_independent(tr, va, te)\n'
    '    missing = [u.audio_path for u in list(tr) + list(va) + list(te)\n'
    '               if not Path(u.audio_path).exists()]\n'
    '    print("{:<10} train={:<4} val={:<3} test={:<3} speaker-independent OK  missing_audio={}".format(\n'
    '        arm, len(tr), len(va), len(te), len(missing)))\n'
    '    assert not missing, "missing audio: {}".format(missing[:3])\n'
    '\n'
    'import torch\n'
    'print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")\n'
))

cells.append(md("## 6. Runner"))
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
    '    # Capture and re-print rather than subprocess.run(): Colab\'s ipykernel replaces\n'
    '    # sys.stdout at the Python level only, so a child process writing to fd 1/2 bypasses it\n'
    '    # and its output - including tracebacks - never reaches the cell. Kaggle\'s papermill did\n'
    '    # capture it, which is why this only shows up here.\n'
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
    '    shutil.make_archive("/content/tharu_asr_results", "zip", "results")\n'
    '    print("  snapshot after " + label, flush=True)\n'
    '    drive_out = globals().get("DRIVE_OUT")\n'
    '    if drive_out is not None:\n'
    '        shutil.copy("/content/tharu_asr_results.zip", drive_out / "tharu_asr_results.zip")\n'
    '        for p in Path("results/metrics").glob("*.json"):\n'
    '            shutil.copy(p, drive_out / p.name)\n'
    '        print("  mirrored to Drive", flush=True)\n'
    '\n'
    '\n'
    'print("runner ready")\n'
))

cells.append(md("""## 7. Arm A — control (`realonly`, 115 real utterances)

The arm that has never been run. Train ~20 min, evaluate ~2 min."""))
cells.append(code(
    'run_step("Train Whisper realonly",\n'
    '         ["src.asr.train_whisper", "--config", "configs/whisper_small_realonly.yaml"])\n'
    'run_step("Evaluate Whisper realonly",\n'
    '         ["src.asr.evaluate_asr", "--config", "configs/whisper_small_realonly.yaml",\n'
    '          "--split", "test"])\n'
    'snapshot("arm A (realonly)")\n'
))

cells.append(md("""## 8. Arm B — treatment (`augmented`, 115 real + 180 synthetic)

Identical val/test splits to arm A, so the two are directly comparable."""))
cells.append(code(
    'run_step("Train Whisper augmented",\n'
    '         ["src.asr.train_whisper", "--config", "configs/whisper_small_augmented.yaml"])\n'
    'run_step("Evaluate Whisper augmented",\n'
    '         ["src.asr.evaluate_asr", "--config", "configs/whisper_small_augmented.yaml",\n'
    '          "--split", "test"])\n'
    'snapshot("arm B (augmented)")\n'
))

cells.append(md("## 9. Tables 5.1 / 5.4 / 5.5 and Figure 5.1"))
cells.append(code(
    'from pathlib import Path\n'
    '\n'
    'for name in ["table_5_1_asr.csv", "table_5_5_ablation.csv", "table_5_4_by_dialect.csv"]:\n'
    '    p = Path("results/tables") / name\n'
    '    print("---", name, "---")\n'
    '    print(p.read_text(encoding="utf-8-sig") if p.exists() else "(missing)")\n'
    '\n'
    'print("=== RUN SUMMARY ===")\n'
    'for nm, ok, optional, mins in STEPS:\n'
    '    print("  {:<8}{:>6.1f} min  {}".format("ok" if ok else "FAILED", mins, nm))\n'
))

cells.append(md("""## 10. Optional — MMS comparison row (~6 min)

Only fills the third row of Table 5.1. Skip it if time or quota is short; nothing in H1 depends
on it."""))
cells.append(code(
    'RUN_MMS = False\n'
    '\n'
    'if RUN_MMS:\n'
    '    if run_step("Train MMS", ["src.asr.train_mms", "--config", "configs/mms.yaml"],\n'
    '                optional=True):\n'
    '        run_step("Evaluate MMS", ["src.asr.evaluate_asr", "--config", "configs/mms.yaml",\n'
    '                                  "--split", "test"], optional=True)\n'
    '    snapshot("MMS")\n'
    'else:\n'
    '    print("skipped - set RUN_MMS = True to include it")\n'
))

cells.append(md("## 11. Download"))
cells.append(code(
    'from pathlib import Path\n'
    'from google.colab import files\n'
    '\n'
    'if Path("/content/tharu_asr_results.zip").exists():\n'
    '    files.download("/content/tharu_asr_results.zip")\n'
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

OUT = "tharu_asr_colab.ipynb"
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(notebook, fh, ensure_ascii=False, indent=1)

print("wrote {} — {} cells ({} code, all parsed OK)".format(OUT, len(cells), len(CODE)))
