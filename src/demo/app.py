"""Gradio demo: record or upload Tharu audio, get a Tharu transcript, a Nepali translation, a
confidence band, and (Phase 0) spoken output (thesis §4.5.2).

The confidence band is shown prominently and a low-confidence result carries an explicit caution —
the tool is designed to signal uncertainty to a community user rather than present every output as
authoritative (§4.5.1, §5.2.3).

Voice output is a Phase-0 approximation: a Nepali TTS voice reads the text, because no Tharu voice
model exists. It is labelled as such in the UI. Voice output matters because a text-only tool serves
only literate users, and first-language literacy among Tharu speakers is limited — see src/tts/.
"""
from __future__ import annotations

import argparse

from ..common.config import load_config


CAUTION = {
    "high": "High confidence.",
    "medium": "Medium confidence — please verify important content.",
    "low": "Low confidence — this output may be unreliable. Treat as a rough guide only.",
}


def build_interface(cfg: dict, enable_voice: bool = True):
    import gradio as gr  # type: ignore
    from ..pipeline.engine import TharuPipeline
    from ..common.confidence import ConfidenceWeights

    pipe = TharuPipeline(
        cfg["asr_model_dir"], cfg["mt_model_dir"], num_beams=5,
        weights=ConfidenceWeights(cfg["confidence"]["asr_weight"], cfg["confidence"]["mt_weight"]),
    )

    speaker = None
    if enable_voice:
        from ..tts.synthesise import TharuSpeaker
        tts_cfg = cfg.get("tts", {}) or {}
        speaker = TharuSpeaker(tts_cfg.get("model", "facebook/mms-tts-npi"))

    def infer(audio_path, speak_which):
        if not audio_path:
            return "", "", "—", None, ""
        out = pipe.run(audio_path)
        badge = f"{out.band.upper()} ({out.confidence:.0%}) — {CAUTION[out.band]}"

        audio_out, voice_note = None, ""
        if speaker is not None:
            text = out.transcript if speak_which == "Tharu transcript" else out.translation
            res = speaker.speak(text)
            if res is not None:
                audio_out = (res.sample_rate, res.audio)
                voice_note = res.disclaimer
            else:
                voice_note = (
                    "Voice output unavailable — "
                    f"{speaker.load_error or 'nothing to speak'}. "
                    "Install transformers/torch and allow the first model download."
                )
        return out.transcript, out.translation, badge, audio_out, voice_note

    with gr.Blocks(title="Tharu Speech Translation") as demo:
        gr.Markdown(
            "# Tharu speech translation\n"
            "Speak or upload Tharu audio. The system transcribes the Tharu speech, translates it to "
            "Nepali, and can read the result aloud. A confidence indicator tells you how much to "
            "trust the result.\n\n"
            "*Voice output note: no Tharu voice model exists yet, so a Nepali voice reads the text. "
            "Pronunciation is approximate — it is an intelligibility aid, not authentic Tharu speech.*"
        )
        audio_in = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Tharu audio")
        speak_which = gr.Radio(
            ["Nepali translation", "Tharu transcript"],
            value="Nepali translation", label="Read aloud",
        )
        transcript_out = gr.Textbox(label="Tharu transcript")
        translation_out = gr.Textbox(label="Nepali translation")
        confidence_out = gr.Textbox(label="Confidence")
        voice_out = gr.Audio(label="Spoken output", type="numpy")
        voice_note_out = gr.Textbox(label="Voice output note", interactive=False)
        gr.Button("Transcribe, Translate & Speak").click(
            infer,
            inputs=[audio_in, speak_which],
            outputs=[transcript_out, translation_out, confidence_out, voice_out, voice_note_out],
        )
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch the Tharu speech-translation demo (§4.5.2).")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--no-voice", action="store_true", help="disable spoken output")
    args = ap.parse_args()
    cfg = load_config(args.config)
    build_interface(cfg, enable_voice=not args.no_voice).launch(share=args.share)


if __name__ == "__main__":
    main()
