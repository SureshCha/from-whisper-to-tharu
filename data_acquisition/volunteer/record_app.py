"""Prompt-driven volunteer recording app (thesis Appendix B sessions).

Presents each reviewed Tharu prompt to the volunteer, records their reading, saves a labelled
16 kHz mono WAV, and appends a ready-to-use row to a session metadata CSV (matching
data/metadata.csv columns) with reviewed=1 left FALSE until a bilingual reviewer confirms the
transcript equals the prompt.

Consent gate: the app refuses to start unless a signed consent_form_id is entered for the speaker.

Run:  python -m data_acquisition.volunteer.record_app --prompts data_acquisition/volunteer/prompts.csv
Requires: gradio, soundfile, librosa.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List


def load_reviewed_prompts(path: str | Path) -> List[Dict[str, str]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if not r.get("prompt_id") or r["prompt_id"].lstrip().startswith("#"):
                continue
            if str(r.get("reviewed", "0")).strip() in {"1", "true", "True"} and r.get("tharu_devanagari", "").strip():
                rows.append(r)
    return rows


def build_app(prompts, out_dir: Path):
    import gradio as gr  # type: ignore
    import soundfile as sf  # type: ignore
    import librosa  # type: ignore

    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(exist_ok=True)
    meta_csv = out_dir / "session_metadata.csv"
    if not meta_csv.exists():
        with meta_csv.open("w", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerow(
                ["utterance_id", "audio_path", "text", "speaker_id", "dialect",
                 "source_type", "duration_s", "nepali_text", "reviewed", "prompt_id", "recorded_utc"])

    state = {"idx": 0}

    def current_prompt():
        if not prompts:
            return "No reviewed prompts found — author Tharu sentences in prompts.csv first."
        p = prompts[state["idx"] % len(prompts)]
        return f"[{p['prompt_id']}] {p['tharu_devanagari']}\n\n({p.get('iso15919','')})"

    def save(speaker_id, consent_form_id, dialect, audio_path):
        if not consent_form_id.strip():
            return "❌ Enter the signed consent form ID before recording.", current_prompt()
        if not speaker_id.strip():
            return "❌ Enter the anonymous speaker ID.", current_prompt()
        if not audio_path:
            return "❌ No audio recorded.", current_prompt()
        p = prompts[state["idx"] % len(prompts)]
        audio, sr = librosa.load(audio_path, sr=16000, mono=True)
        utt_id = f"{speaker_id}_{p['prompt_id']}"
        dest = audio_dir / f"{utt_id}.wav"
        sf.write(str(dest), audio, 16000)
        with meta_csv.open("a", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerow(
                [utt_id, str(dest), p["tharu_devanagari"], speaker_id,
                 dialect or p.get("dialect", ""), "volunteer", round(len(audio) / 16000, 2),
                 "", 0, p["prompt_id"], datetime.now(timezone.utc).isoformat()])
        state["idx"] += 1
        return f"✅ Saved {utt_id} ({len(audio)/16000:.1f}s). Next prompt below.", current_prompt()

    with gr.Blocks(title="Tharu volunteer recording") as demo:
        gr.Markdown("# Tharu volunteer recording session\nRead each sentence aloud in your normal voice.")
        with gr.Row():
            speaker = gr.Textbox(label="Anonymous speaker ID (e.g. spk_v01)")
            consent = gr.Textbox(label="Signed consent form ID (required)")
            dialect = gr.Dropdown(["chitwan", "dangaura", "kathariya", "other"], label="Dialect")
        prompt_box = gr.Textbox(label="Please read this aloud", value=current_prompt(), lines=4, interactive=False)
        audio_in = gr.Audio(sources=["microphone"], type="filepath", label="Recording")
        status = gr.Textbox(label="Status", interactive=False)
        gr.Button("Save & next").click(save, [speaker, consent, dialect, audio_in], [status, prompt_box])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description="Volunteer recording app (Appendix B).")
    ap.add_argument("--prompts", default="data_acquisition/volunteer/prompts.csv")
    ap.add_argument("--out", default="data/raw/volunteer_sessions")
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    prompts = load_reviewed_prompts(args.prompts)
    if not prompts:
        print("WARNING: no reviewed prompts — the app will run but show a placeholder until "
              "prompts.csv has native-speaker-authored, reviewed=1 sentences.")
    build_app(prompts, Path(args.out)).launch(share=args.share)


if __name__ == "__main__":
    main()
