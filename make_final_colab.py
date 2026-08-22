"""Build tharu_final_colab.ipynb — retrain both models AND actually bring the weights home.

Why this notebook exists. The earlier ASR notebook ended with:

    shutil.make_archive("/content/tharu_asr_results", "zip", "results")

It archived `results/` and never `checkpoints/`. The metrics came back; the weights never did. That is
why tharu_checkpoints.zip contains a single empty `mbart-tharu-nepali/` directory, why the control-arm
Whisper weights are gone, and why the only usable checkpoint on the local machine is a mid-training
step-200 file from the augmented arm.

What this notebook does differently:

  * exports each model with save_pretrained() into checkpoints/<name>/final the moment training ends,
    so a session wall cannot cost the weights
  * strips optimizer.pt, scheduler.pt, scaler.pt and rng_state.pth before archiving — optimizer state
    is 1.9 GB per Whisper checkpoint and useless for inference
  * saves mBART in fp16, halving 2.4 GB to roughly 1.2 GB with no material effect on inference
  * copies each archive to Drive as soon as it is written, per model, not once at the end
  * VERIFIES the archive before declaring success: every model.safetensors inside must exceed a size
    floor, so a zip of empty directories can never again be reported as done

Trains the CONTROL arm (whisper_small_realonly, the WER 97.9 arm) and mBART Tharu->Nepali — the two
configurations the thesis actually reports.

Every code cell is ast.parse()'d here so a syntax error surfaces locally rather than after the upload.
"""
import ast
import json
from pathlib import Path

OUT = Path("tharu_final_colab.ipynb")


def md(txt):
    return {"cell_type": "markdown", "metadata": {}, "source": txt.splitlines(keepends=True)}


def code(txt):
    ast.parse(txt)                      # fail here, not after a 55 MB upload
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": txt.splitlines(keepends=True)}


cells = []

cells.append(md("""# From Whisper to Tharu — final training run, with checkpoint recovery

Produces the two checkpoints the thesis reports and **brings them back**:

| Model | Directory | Approx. download |
|---|---|---|
| Whisper-small, control arm | `checkpoints/whisper-tharu-small-realonly/final` | ~0.97 GB |
| mBART-50 Tharu→Nepali | `checkpoints/mbart-tharu-nepali/final` | ~1.2 GB (fp16) |

**Runtime → Change runtime type → T4 GPU** before running anything.

Order matters: ASR trains first and is archived before MT starts, so a disconnect costs the later
model only."""))

cells.append(md("## 0. GPU"))
cells.append(code(
    'import subprocess\n'
    'print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout or "NO GPU — set Runtime > T4")\n'
))

cells.append(md("## 1. Dependencies"))
cells.append(code(
    'import subprocess, sys\n'
    '\n'
    'PKGS = ["transformers>=4.46", "datasets", "accelerate", "evaluate", "jiwer",\n'
    '        "sacrebleu", "librosa", "soundfile", "sentencepiece", "pyyaml"]\n'
    'p = subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + PKGS,\n'
    '                   capture_output=True, text=True)\n'
    'print(p.stdout[-1500:]); print(p.stderr[-1500:])\n'
    '\n'
    '# verify by import, not by pip exit code: a satisfied-but-too-old package installs "fine"\n'
    'import importlib\n'
    'for m in ["transformers", "datasets", "accelerate", "evaluate", "jiwer", "sacrebleu",\n'
    '          "librosa", "soundfile", "sentencepiece", "yaml"]:\n'
    '    importlib.import_module(m)\n'
    'import transformers\n'
    'print("transformers", transformers.__version__)\n'
    'assert tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (4, 46), \\\n'
    '    "src/mt/train_mbart.py passes processing_class=, which needs transformers >= 4.46"\n'
))

cells.append(md("""## 2. Mount Drive

Strongly recommended. Each archive is copied here the moment it is written, so a session wall or a
dropped connection cannot cost you the weights a second time."""))
cells.append(code(
    'from pathlib import Path\n'
    '\n'
    'NEED = 2_600_000_000        # ~1.0 GB Whisper + ~1.2 GB mBART + results, plus headroom\n'
    'DRIVE_OUT = None\n'
    'try:\n'
    '    from google.colab import drive\n'
    '    drive.mount("/content/drive")\n'
    '    DRIVE_OUT = Path("/content/drive/MyDrive/tharu_final")\n'
    '    DRIVE_OUT.mkdir(parents=True, exist_ok=True)\n'
    '\n'
    '    # The archives total roughly 2.4 GB. A Drive that cannot hold them is worse than\n'
    '    # no Drive at all: the copy fails late, mid-run, and takes the training cell with\n'
    '    # it. Better to find out now, before any GPU time is spent.\n'
    '    import shutil as _sh\n'
    '    free = _sh.disk_usage(str(DRIVE_OUT)).free\n'
    '    print("Drive free space: %.2f GB" % (free / 1e9))\n'
    '    if free < NEED:\n'
    '        DRIVE_OUT = None\n'
    '        print("NOT ENOUGH ROOM - need %.1f GB. Mirroring is now DISABLED."\n'
    '              % (NEED / 1e9))\n'
    '        print("The run will proceed. Download both weight archives from"\n'
    '              " section 9 before the session ends - they are your only copies.")\n'
    '        print("To re-enable: free space at drive.google.com, EMPTY THE TRASH,"\n'
    '              " wait a few minutes for Colab to see it, re-run this cell.")\n'
    '    else:\n'
    '        print("Drive ready:", DRIVE_OUT)\n'
    'except Exception as e:\n'
    '    print("Drive unavailable (" + str(e) + ") — weights will live only in this session")\n'
))

cells.append(md("""## 3. Upload

Upload **both** zips at the prompt (Ctrl-click to select both):

- `tharu-pipeline-code.zip` — `src/`, `configs/`, `tests/`
- `tharu-asr-data.zip` — segment WAVs, manifests, and `data/parallel/tharu_nepali.tsv`"""))
cells.append(code(
    'import os, zipfile\n'
    'from pathlib import Path\n'
    'from google.colab import files\n'
    '\n'
    'os.makedirs("/content/work", exist_ok=True)\n'
    'os.chdir("/content/work")\n'
    'for fname in files.upload():\n'
    '    if fname.endswith(".zip"):\n'
    '        with zipfile.ZipFile(fname) as zf:\n'
    '            zf.extractall(".")\n'
    '        print("extracted", fname)\n'
    '\n'
    'have_code = Path("src").is_dir() and Path("configs").is_dir()\n'
    'have_wav = any(Path("data").rglob("*.wav")) if Path("data").is_dir() else False\n'
    'have_mani = Path("data/manifests_realonly/train.jsonl").exists()\n'
    'have_par = Path("data/parallel/tharu_nepali.tsv").exists()\n'
    'print("code:", have_code, "| wav:", have_wav, "| manifests:", have_mani, "| parallel:", have_par)\n'
    'assert have_code, "upload tharu-pipeline-code.zip"\n'
    'assert have_wav and have_mani, "upload tharu-asr-data.zip"\n'
    'assert have_par, "data/parallel/tharu_nepali.tsv is missing — MT cannot train"\n'
))

cells.append(md("## 4. Runner and the checkpoint exporter"))
cells.append(code(
    'import os, shutil, subprocess, sys, time, zipfile\n'
    'from pathlib import Path\n'
    '\n'
    'os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"   # a 1.2 MB tqdm line truncates the log\n'
    'STEPS = []\n'
    '\n'
    '\n'
    'def run(name, args):\n'
    '    """Run a module, streaming its output. Colab does not surface a child\'s fd 1/2."""\n'
    '    print("\\n=== " + name + " ===", flush=True)\n'
    '    t0 = time.time()\n'
    '    proc = subprocess.Popen([sys.executable, "-u", "-m"] + args, cwd=str(Path.cwd()),\n'
    '                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,\n'
    '                            text=True, bufsize=1)\n'
    '    for line in proc.stdout:\n'
    '        print(line, end="", flush=True)\n'
    '    rc = proc.wait()\n'
    '    mins = (time.time() - t0) / 60\n'
    '    STEPS.append((name, rc == 0, mins))\n'
    '    print(("  OK  " if rc == 0 else "  FAILED  ") + name + "  ({:.1f} min)".format(mins), flush=True)\n'
    '    if rc != 0:\n'
    '        raise RuntimeError(name + " exited " + str(rc))\n'
    '\n'
    '\n'
    'JUNK = {"optimizer.pt", "scheduler.pt", "scaler.pt", "rng_state.pth", "training_args.bin"}\n'
    'FLOOR = 100_000_000          # any real safetensors here is >= 400 MB; 100 MB catches truncation\n'
    '\n'
    '\n'
    'def export(model_dir, archive_name, half=False):\n'
    '    """Consolidate a trained model, strip training state, archive, verify, copy to Drive.\n'
    '\n'
    '    The previous notebook archived results/ and never checkpoints/, which is why no weights\n'
    '    ever came back. This function refuses to report success unless the archive really holds\n'
    '    non-trivial weight files.\n'
    '    """\n'
    '    src = Path(model_dir)\n'
    '    assert src.is_dir(), "no such model dir: " + str(src)\n'
    '\n'
    '    final = src / "final"\n'
    '    if not (final / "model.safetensors").exists():\n'
    '        # fall back to the highest checkpoint-N if the trainer did not write a final save\n'
    '        cands = sorted(src.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))\n'
    '        pick = cands[-1] if cands else src\n'
    '        final.mkdir(parents=True, exist_ok=True)\n'
    '        for f in pick.iterdir():\n'
    '            if f.is_file() and f.name not in JUNK:\n'
    '                shutil.copy2(f, final / f.name)\n'
    '        print("  consolidated from", pick.name)\n'
    '\n'
    '        # A checkpoint-N carries weights and config but not the tokenizer: the\n'
    '        # trainer saves the processor to the parent output_dir. Without this\n'
    '        # backfill the exported directory loads but decodes to empty strings.\n'
    '        for f in src.iterdir():\n'
    '            if f.is_file() and f.name not in JUNK and not (final / f.name).exists():\n'
    '                shutil.copy2(f, final / f.name)\n'
    '                print("  backfilled from parent:", f.name)\n'
    '\n'
    '    if half:\n'
    '        import torch\n'
    '        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer\n'
    '        m = AutoModelForSeq2SeqLM.from_pretrained(str(final), torch_dtype=torch.float16)\n'
    '        m.save_pretrained(str(final), safe_serialization=True)\n'
    '        try:\n'
    '            AutoTokenizer.from_pretrained(str(final)).save_pretrained(str(final))\n'
    '        except Exception as e:\n'
    '            print("  tokenizer re-save skipped:", e)\n'
    '        print("  re-saved in fp16")\n'
    '\n'
    '    for f in list(final.rglob("*")):\n'
    '        if f.is_file() and f.name in JUNK:\n'
    '            f.unlink()\n'
    '\n'
    '    # Loadable, not merely present. An unloadable directory is the failure this\n'
    '    # function exists to catch, and it must surface here rather than three cells on.\n'
    '    try:\n'
    '        from transformers import AutoProcessor, AutoTokenizer\n'
    '        try:\n'
    '            AutoProcessor.from_pretrained(str(final))\n'
    '        except Exception:\n'
    '            AutoTokenizer.from_pretrained(str(final))\n'
    '        print("  processor/tokenizer loads from the exported directory")\n'
    '    except Exception as e:\n'
    '        print("  WARNING: exported dir has no usable tokenizer (%s: %s)"\n'
    '              % (type(e).__name__, e))\n'
    '        print("  fetch it locally with setup_demo.py before running the demo")\n'
    '\n'
    '    zip_path = Path("/content/" + archive_name + ".zip")\n'
    '    if zip_path.exists():\n'
    '        zip_path.unlink()\n'
    '    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:\n'
    '        for f in final.rglob("*"):\n'
    '            if f.is_file():\n'
    '                z.write(f, str(Path(archive_name) / f.relative_to(final)))\n'
    '\n'
    '    with zipfile.ZipFile(zip_path) as z:\n'
    '        weights = [i for i in z.infolist() if i.filename.endswith((".safetensors", ".bin"))]\n'
    '        assert weights, "ARCHIVE HAS NO WEIGHT FILES — this is the old failure, do not proceed"\n'
    '        biggest = max(i.file_size for i in weights)\n'
    '        assert biggest >= FLOOR, "weights look truncated: largest is %d bytes" % biggest\n'
    '        print("  archive: %.2f GB on disk, %d weight file(s), largest %.0f MB"\n'
    '              % (zip_path.stat().st_size / 1e9, len(weights), biggest / 1e6))\n'
    '\n'
    '    # The mirror is a convenience. The archive is already written and verified in\n'
    '    # /content by this point, so a Drive failure - quota, Errno 5, revoked mount -\n'
    '    # must not abort the run and cost the model that trains after this one.\n'
    '    drive = globals().get("DRIVE_OUT")\n'
    '    if drive is not None:\n'
    '        try:\n'
    '            shutil.copy(zip_path, Path(drive) / zip_path.name)\n'
    '            print("  copied to Drive:", Path(drive) / zip_path.name)\n'
    '        except Exception as e:\n'
    '            print("  DRIVE COPY FAILED (%s): %s" % (type(e).__name__, e))\n'
    '            print("  archive is intact at %s - download it from section 9"\n'
    '                  % zip_path)\n'
    '    else:\n'
    '        print("  WARNING: no Drive — download this before the session ends")\n'
    '    return zip_path\n'
    '\n'
    '\n'
    'print("runner ready")\n'
))

cells.append(md("""## 5. Train the ASR control arm

`configs/whisper_small_realonly.yaml` — the arm the thesis reports at WER 97.9. Roughly 20 minutes on
a T4. Archived immediately afterwards."""))
cells.append(code(
    'run("train Whisper (control arm)",\n'
    '    ["src.asr.train_whisper", "--config", "configs/whisper_small_realonly.yaml"])\n'
    'run("evaluate Whisper (control arm)",\n'
    '    ["src.asr.evaluate_asr", "--config", "configs/whisper_small_realonly.yaml", "--split", "test"])\n'
    '\n'
    'ASR_ZIP = export("checkpoints/whisper-tharu-small-realonly", "whisper-tharu-small-realonly")\n'
))

cells.append(md("""## 6. Train mBART Tharu→Nepali

30–90 minutes. Saved in fp16 to keep the download near 1.2 GB."""))
cells.append(code(
    'run("train mBART (Tharu->Nepali)", ["src.mt.train_mbart", "--config", "configs/mbart50.yaml"])\n'
    'run("evaluate mBART", ["src.mt.evaluate_mt", "--config", "configs/mbart50.yaml", "--split", "test"])\n'
    '\n'
    'MT_ZIP = export("checkpoints/mbart-tharu-nepali", "mbart-tharu-nepali", half=True)\n'
))

cells.append(md("""## 7. End-to-end pipeline

Now that both models exist locally, this produces the real predictions file with transcript,
translation and composite confidence per utterance."""))
cells.append(code(
    'import yaml\n'
    'from pathlib import Path\n'
    '\n'
    'cfg = yaml.safe_load(Path("configs/pipeline.yaml").read_text())\n'
    'cfg["asr_model_dir"] = "checkpoints/whisper-tharu-small-realonly/final"\n'
    'cfg["mt_model_dir"] = "checkpoints/mbart-tharu-nepali/final"\n'
    'cfg.setdefault("tts", {})["enabled"] = False\n'
    'Path("configs/pipeline_run.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True))\n'
    'print("asr:", cfg["asr_model_dir"], "\\nmt: ", cfg["mt_model_dir"])\n'
    '\n'
    'run("end-to-end pipeline",\n'
    '    ["src.pipeline.run_pipeline", "--config", "configs/pipeline_run.yaml", "--split", "test"])\n'
    'run("aggregate tables", ["src.eval.aggregate"])\n'
))

cells.append(md("## 8. Results archive and final check"))
cells.append(code(
    'import shutil\n'
    'from pathlib import Path\n'
    '\n'
    'shutil.make_archive("/content/tharu_results_final", "zip", "results")\n'
    'drive = globals().get("DRIVE_OUT")\n'
    'if drive is not None:\n'
    '    try:\n'
    '        shutil.copy("/content/tharu_results_final.zip", Path(drive) / "tharu_results_final.zip")\n'
    '    except Exception as e:\n'
    '        print("Drive copy of results failed (%s) - download it instead"\n'
    '              % type(e).__name__)\n'
    '\n'
    'print("\\nSTEP SUMMARY")\n'
    'for name, ok, mins in STEPS:\n'
    '    print("  %-38s %-6s %5.1f min" % (name, "OK" if ok else "FAIL", mins))\n'
    '\n'
    'print("\\nARTEFACTS")\n'
    'for p in ["/content/whisper-tharu-small-realonly.zip",\n'
    '          "/content/mbart-tharu-nepali.zip",\n'
    '          "/content/tharu_results_final.zip"]:\n'
    '    f = Path(p)\n'
    '    print("  %-46s %s" % (f.name, ("%.2f GB" % (f.stat().st_size / 1e9)) if f.exists() else "MISSING"))\n'
    '\n'
    'print("\\nHeadline metrics:")\n'
    'import json\n'
    'for m in ["asr_whisper_small_realonly", "mt_mbart50"]:\n'
    '    fp = Path("results/metrics/%s.json" % m)\n'
    '    if fp.exists():\n'
    '        d = json.loads(fp.read_text())\n'
    '        print("  %-30s %s" % (m, d.get("aggregate") or d.get("fine_tuned")))\n'
))

cells.append(md("""## 9. Download

Prefer Drive — a 1.2 GB browser download from Colab frequently stalls. These are only for if Drive
was unavailable."""))
cells.append(code(
    'from google.colab import files\n'
    '\n'
    '# uncomment what you need\n'
    '# If Drive mirroring was disabled, the two lines below are your ONLY copies of the\n'
    '# weights. Uncomment both and run this cell before the session ends.\n'
    '# files.download("/content/whisper-tharu-small-realonly.zip")\n'
    '# files.download("/content/mbart-tharu-nepali.zip")\n'
    'files.download("/content/tharu_results_final.zip")\n'
))

cells.append(md("""## 10. Placing them locally

Unzip both so the layout is:

```
tharu-pipeline/checkpoints/whisper-tharu-small-realonly/final/
tharu-pipeline/checkpoints/mbart-tharu-nepali/final/
```

Then run the demo:

```
python -m src.demo.app --config configs/pipeline_local.yaml --no-voice
```"""))

nb = {"cells": cells,
      "metadata": {"accelerator": "GPU",
                   "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}

OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
n_code = sum(1 for c in cells if c["cell_type"] == "code")
print("wrote %s: %d cells (%d code, all ast.parse'd)" % (OUT, len(cells), n_code))
