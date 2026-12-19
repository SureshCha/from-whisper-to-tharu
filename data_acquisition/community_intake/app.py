"""Gradio pages for private local and public, consent-gated Tharu contributions."""
from __future__ import annotations

import argparse
from pathlib import Path

from .store import (
    ALLOWED_AUDIO_SUFFIXES,
    DEFAULT_OUT_DIR,
    IntakeError,
    MAX_AUDIO_BYTES,
    get_public_contribution,
    list_public,
    list_pending,
    review_submission,
    submit_contribution,
    withdraw_contribution,
)


def prepare_preview(audio):
    if not audio:
        return None, "No recording or upload is available to preview."
    audio_file = Path(audio)
    if not audio_file.is_file() or audio_file.stat().st_size == 0:
        return None, "No audio data was received. Check your microphone or try uploading an audio file."
    if audio_file.suffix.lower() not in ALLOWED_AUDIO_SUFFIXES:
        return None, "Use WAV, MP3, M4A, FLAC, OGG, or WebM audio."
    if audio_file.stat().st_size > MAX_AUDIO_BYTES:
        return None, "Audio files must be 25 MB or smaller."

    try:
        import librosa  # type: ignore

        samples, sample_rate = librosa.load(str(audio_file), sr=None, mono=True)
    except (ImportError, OSError, RuntimeError, ValueError):
        return None, "Audio could not be decoded. Check microphone access or upload a valid audio file."
    if samples.size == 0:
        return None, "The recording is empty. Check microphone access and record again."
    return (sample_rate, samples), "Preview ready. Use the player controls to listen."


def build_app(out_dir: str | Path = DEFAULT_OUT_DIR):
    import gradio as gr  # type: ignore

    storage_root = Path(out_dir).expanduser().resolve()

    def submit(audio, dialect, tharu_text, nepali_text, source_url, source_notes,
               permission_confirmed, research_consent, public_release):
        try:
            submission_id, receipt = submit_contribution(
                audio_path=audio,
                dialect=dialect or "",
                tharu_text=tharu_text or "",
                nepali_text=nepali_text or "",
                source_url=source_url or "",
                source_notes=source_notes or "",
                permission_confirmed=permission_confirmed,
                research_training_consent=research_consent,
                public_release_opt_in=public_release,
                out_dir=out_dir,
            )
        except IntakeError as exc:
            return str(exc), ""
        return (
            "Your contribution is saved privately for curator review. It is not public and is not "
            f"added to the training corpus. Local storage: {storage_root}",
            f"Submission: {submission_id}\nWithdrawal receipt code: {receipt}\n"
            "Save this code privately if you may want to withdraw your contribution.",
        )

    def review(submission_id, decision, notes):
        try:
            message = review_submission(
                submission_id or "",
                "approved" if decision == "Approve for further research review" else "rejected",
                notes or "",
                out_dir=out_dir,
            )
        except IntakeError as exc:
            message = str(exc)
        return message, list_pending(out_dir)

    def withdraw(receipt):
        if not receipt or not receipt.strip():
            return "Enter the withdrawal receipt code."
        if withdraw_contribution(receipt, out_dir=out_dir):
            return "The contribution content was deleted. A minimal non-identifying status record remains."
        return "No active submission matched that receipt code."

    with gr.Blocks(title="Tharu community contributions") as demo:
        gr.Markdown(
            "# Contribute Tharu language material\n"
            "This is a local research prototype. It runs only on this computer and does not publish "
            "submissions or automatically add them to a model.\n\n"
            "Do not submit names, contact details, private conversations, or material you do not have "
            "permission to contribute. Social-media and internet links are stored as leads only: "
            "the page does not open, scrape, or download them. A curator must verify rights before "
            "using linked material."
        )
        with gr.Tab("Contribute"):
            audio = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Record your own voice or upload audio (optional; max 25 MB)",
            )
            gr.Markdown(
                "After recording, click **Prepare playback preview** and listen before submitting. "
                "If the microphone selector says no device is available, allow microphone access "
                "or use **Upload file** instead."
            )
            preview_button = gr.Button("Prepare playback preview")
            audio_preview = gr.Audio(label="Listen to your recording", interactive=False)
            preview_status = gr.Textbox(label="Playback status", interactive=False)
            audio.change(
                prepare_preview,
                inputs=audio,
                outputs=[audio_preview, preview_status],
            )
            preview_button.click(
                prepare_preview,
                inputs=audio,
                outputs=[audio_preview, preview_status],
            )
            gr.Markdown(
                f"After a successful submission, audio is stored under `{storage_root / 'audio'}` "
                f"and submission details under `{storage_root / 'submissions'}`. Before submission, "
                "the recording is only in the app's temporary upload area."
            )
            dialect = gr.Dropdown(
                choices=["kathariya", "dangaura", "chitwan", "other", "unspecified"],
                value="unspecified",
                allow_custom_value=True,
                label="Tharu dialect (optional)",
            )
            tharu_text = gr.Textbox(label="Tharu text or transcript (optional)", lines=3, max_lines=8)
            nepali_text = gr.Textbox(label="Nepali translation (optional)", lines=3, max_lines=8)
            source_url = gr.Textbox(
                label="Social-media or internet source link (optional; link only, not downloaded)",
                placeholder="https://...",
            )
            source_notes = gr.Textbox(
                label="Context or rights information (optional)",
                lines=2,
                max_lines=4,
            )
            permission = gr.Checkbox(
                label="For audio/text I submit: I am the speaker/content owner or have permission to contribute it."
            )
            research_consent = gr.Checkbox(
                label="I explicitly consent to my submitted audio/text being stored for research and possible model training."
            )
            public_release = gr.Checkbox(
                label="I separately opt in to possible public release of my directly submitted material if rights are verified."
            )
            gr.Markdown(
                "A social-media or internet link can be submitted as a lead without claiming ownership. "
                "Linked media will not be used unless a curator verifies permission. Public release is "
                "optional and is never enabled by the research/training consent."
            )
            submit_button = gr.Button("Submit for private review", variant="primary")
            submit_status = gr.Textbox(label="Status", interactive=False)
            receipt_output = gr.Textbox(label="Private receipt code", interactive=False, lines=3)
            submit_button.click(
                submit,
                inputs=[
                    audio, dialect, tharu_text, nepali_text, source_url, source_notes,
                    permission, research_consent, public_release,
                ],
                outputs=[submit_status, receipt_output],
            )

        with gr.Tab("Curator review (local only)"):
            gr.Markdown(
                "This review panel is intended only for the local curator. Approving a record marks "
                "it for further research review; it does not add it to training data. Rejection "
                "deletes the submitted content."
            )
            queue = gr.JSON(label="Pending contributions")
            refresh = gr.Button("Refresh pending queue")
            refresh.click(lambda: list_pending(out_dir), outputs=queue)
            submission_id = gr.Textbox(label="Submission ID to review")
            decision = gr.Radio(
                ["Approve for further research review", "Reject and delete"],
                label="Decision",
            )
            review_notes = gr.Textbox(label="Curator notes (optional)", lines=2, max_lines=4)
            review_button = gr.Button("Save curator decision")
            review_status = gr.Textbox(label="Review status", interactive=False)
            review_button.click(
                review,
                inputs=[submission_id, decision, review_notes],
                outputs=[review_status, queue],
            )

        with gr.Tab("Withdraw a contribution"):
            gr.Markdown(
                "Enter the receipt code shown after submission. The contribution's text and audio "
                "will be deleted; only a minimal non-identifying status record remains."
            )
            receipt = gr.Textbox(label="Withdrawal receipt code")
            withdraw_button = gr.Button("Delete my contribution")
            withdraw_status = gr.Textbox(label="Status", interactive=False)
            withdraw_button.click(withdraw, inputs=receipt, outputs=withdraw_status)
    return demo


def build_public_app(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    collection_open: bool = False,
    publish_immediately: bool = False,
    consent_text: str = "",
    consent_version: str = "",
):
    import gradio as gr  # type: ignore

    if collection_open and not consent_text.strip():
        raise ValueError("Approved consent wording is required before opening public collection.")

    storage_root = Path(out_dir).expanduser().resolve()

    def submit(audio, dialect, tharu_text, nepali_text, source_url, source_notes,
               permission_confirmed, research_consent, public_release):
        if not collection_open:
            return "Contributions are not open yet. Do not send recordings or personal material.", ""
        try:
            submission_id, receipt = submit_contribution(
                audio_path=audio,
                dialect=dialect or "",
                tharu_text=tharu_text or "",
                nepali_text=nepali_text or "",
                source_url=source_url or "",
                source_notes=source_notes or "",
                permission_confirmed=permission_confirmed,
                research_training_consent=research_consent,
                public_release_opt_in=public_release,
                publish_immediately=publish_immediately,
                consent_version=consent_version,
                out_dir=out_dir,
            )
        except IntakeError as exc:
            return str(exc), ""
        if publish_immediately and public_release:
            status = "Your contribution is published publicly now."
        else:
            status = "Your contribution is saved privately for curator review."
        return (
            f"{status} It is not automatically added to the training corpus.",
            f"Submission: {submission_id}\nWithdrawal receipt code: {receipt}\n"
            "Save this code privately if you may want to withdraw your contribution.",
        )

    def withdraw(receipt):
        if not receipt or not receipt.strip():
            return "Enter the withdrawal receipt code."
        if withdraw_contribution(receipt, out_dir=out_dir):
            return "The contribution content was deleted. A minimal non-identifying status record remains."
        return "No active submission matched that receipt code."

    def refresh_publications():
        return gr.Dropdown(
            choices=[("Choose a published contribution", "")]
            + [(item["submission_id"], item["submission_id"]) for item in list_public(out_dir)],
            value="",
        )

    def show_publication(submission_id):
        if not submission_id:
            return "Choose a published contribution.", None
        try:
            record = get_public_contribution(submission_id, out_dir)
        except IntakeError:
            return "Published contribution was not found.", None
        details = "\n".join(
            (
                f"Dialect: {record['dialect'] or 'unspecified'}",
                f"Tharu: {record['tharu_text'] or '—'}",
                f"Nepali: {record['nepali_text'] or '—'}",
            )
        )
        return details, record["audio_path"]

    with gr.Blocks(title="Tharu community contributions") as demo:
        gr.Markdown(
            "# Contribute Tharu language material\n"
            "This project collects Tharu recordings, text, translations, and source leads. "
            "External links are stored as leads only; linked media is never downloaded."
        )
        if not collection_open:
            gr.Markdown(
                "## Contributions are not open yet\n"
                "The submission form is disabled while consent wording and reliable private storage "
                "are being prepared. Please do not send recordings or personal material."
            )
        else:
            gr.Markdown(consent_text)

        with gr.Tab("Contribute"):
            audio = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Record your own voice or upload audio (max 25 MB)",
                interactive=collection_open,
            )
            preview_button = gr.Button("Prepare playback preview", interactive=collection_open)
            audio_preview = gr.Audio(label="Listen to your recording", interactive=False)
            preview_status = gr.Textbox(label="Playback status", interactive=False)
            audio.change(
                prepare_preview,
                inputs=audio,
                outputs=[audio_preview, preview_status],
            )
            preview_button.click(
                prepare_preview,
                inputs=audio,
                outputs=[audio_preview, preview_status],
            )
            dialect = gr.Dropdown(
                choices=["kathariya", "dangaura", "chitwan", "other", "unspecified"],
                value="unspecified",
                allow_custom_value=True,
                label="Tharu dialect (optional)",
                interactive=collection_open,
            )
            tharu_text = gr.Textbox(
                label="Tharu text or transcript (optional)",
                lines=3,
                max_lines=8,
                interactive=collection_open,
            )
            nepali_text = gr.Textbox(
                label="Nepali translation (optional)",
                lines=3,
                max_lines=8,
                interactive=collection_open,
            )
            source_url = gr.Textbox(
                label="Social-media or internet source link (optional; link only)",
                placeholder="https://...",
                interactive=collection_open,
            )
            source_notes = gr.Textbox(
                label="Context or rights information (optional)",
                lines=2,
                max_lines=4,
                interactive=collection_open,
            )
            permission = gr.Checkbox(
                label="I am the speaker/content owner or have permission to contribute this material.",
                interactive=collection_open,
            )
            research_consent = gr.Checkbox(
                label="I explicitly consent to research and possible model-training use.",
                interactive=collection_open,
            )
            public_release = gr.Checkbox(
                label="I separately agree that my directly submitted material may be published "
                "immediately and accessed by anyone.",
                visible=publish_immediately,
                interactive=collection_open and publish_immediately,
            )
            submit_button = gr.Button(
                "Submit contribution",
                variant="primary",
                interactive=collection_open,
            )
            submit_status = gr.Textbox(label="Status", interactive=False)
            receipt_output = gr.Textbox(label="Private receipt code", interactive=False, lines=3)
            submit_button.click(
                submit,
                inputs=[
                    audio, dialect, tharu_text, nepali_text, source_url, source_notes,
                    permission, research_consent, public_release,
                ],
                outputs=[submit_status, receipt_output],
            )

        with gr.Tab("Published contributions"):
            published_id = gr.Dropdown(
                choices=[("Choose a published contribution", "")]
                + [(item["submission_id"], item["submission_id"]) for item in list_public(out_dir)],
                label="Published contribution",
                value="",
            )
            refresh = gr.Button("Refresh published contributions")
            published_details = gr.Textbox(label="Contribution", interactive=False, lines=5)
            published_audio = gr.Audio(label="Published recording", interactive=False)
            refresh.click(refresh_publications, outputs=published_id)
            published_id.change(
                show_publication,
                inputs=published_id,
                outputs=[published_details, published_audio],
            )

        with gr.Tab("Withdraw a contribution"):
            gr.Markdown(
                "Enter the private receipt code shown after submission to request deletion of "
                "your contribution, including a published recording."
            )
            receipt = gr.Textbox(label="Withdrawal receipt code")
            withdraw_button = gr.Button("Delete my contribution")
            withdraw_status = gr.Textbox(label="Status", interactive=False)
            withdraw_button.click(withdraw, inputs=receipt, outputs=withdraw_status)
    return demo


def build_curator_app(out_dir: str | Path = DEFAULT_OUT_DIR):
    import gradio as gr  # type: ignore

    def review(submission_id, decision, notes):
        try:
            message = review_submission(
                submission_id or "",
                "approved" if decision == "Approve for further research review" else "rejected",
                notes or "",
                out_dir=out_dir,
            )
        except IntakeError as exc:
            message = str(exc)
        return message, list_pending(out_dir)

    with gr.Blocks(title="Tharu curator review") as demo:
        gr.Markdown(
            "# Curator review\n"
            "This page must be protected by curator authentication. Approval marks a record for "
            "further research review; it does not add the material to training data."
        )
        queue = gr.JSON(label="Pending contributions")
        refresh = gr.Button("Refresh pending queue")
        refresh.click(lambda: list_pending(out_dir), outputs=queue)
        submission_id = gr.Textbox(label="Submission ID to review")
        decision = gr.Radio(
            ["Approve for further research review", "Reject and delete"],
            label="Decision",
        )
        review_notes = gr.Textbox(label="Curator notes (optional)", lines=2, max_lines=4)
        review_button = gr.Button("Save curator decision")
        review_status = gr.Textbox(label="Review status", interactive=False)
        review_button.click(
            review,
            inputs=[submission_id, decision, review_notes],
            outputs=[review_status, queue],
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local Tharu contribution intake page.")
    parser.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="private local storage directory")
    parser.add_argument("--port", type=int, default=7860, help="local web server port")
    args = parser.parse_args()
    build_app(Path(args.out)).launch(server_name="127.0.0.1", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
