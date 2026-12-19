"""Public contribution UI with a separately authenticated curator workspace."""
from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
import uvicorn
from fastapi import FastAPI

from data_acquisition.community_intake.app import build_curator_app, build_public_app


def _enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}


data_dir = Path(os.environ.get("THARU_DATA_DIR", "/data/community_submissions"))
collection_open = _enabled("THARU_COLLECTION_OPEN")
publish_immediately = _enabled("THARU_PUBLISH_IMMEDIATELY")
consent_text = os.environ.get("THARU_CONSENT_TEXT", "")
consent_version = os.environ.get("THARU_CONSENT_VERSION", "").strip()
storage_is_persistent = _enabled("THARU_PERSISTENT_STORAGE")
curator_username = os.environ.get("THARU_CURATOR_USERNAME", "")
curator_password = os.environ.get("THARU_CURATOR_PASSWORD", "")

if not curator_username or len(curator_password) < 16:
    raise RuntimeError(
        "Set THARU_CURATOR_USERNAME and a THARU_CURATOR_PASSWORD of at least 16 characters."
    )
if collection_open and not consent_version:
    raise RuntimeError("Set THARU_CONSENT_VERSION only after consent wording is approved.")
if collection_open and not storage_is_persistent:
    raise RuntimeError("Public collection requires an explicitly configured persistent storage volume.")
if collection_open and "THARU_DATA_DIR" not in os.environ:
    raise RuntimeError("Set THARU_DATA_DIR explicitly to the verified persistent storage path.")
if collection_open and not data_dir.is_absolute():
    raise RuntimeError("THARU_DATA_DIR must be an absolute path for public collection.")
if collection_open and publish_immediately and not consent_text.strip():
    raise RuntimeError("Immediate public release requires approved public-release consent wording.")

data_dir.mkdir(parents=True, exist_ok=True)
public_audio_dir = data_dir / "public_audio"
public_audio_dir.mkdir(parents=True, exist_ok=True)
public_app = build_public_app(
    data_dir,
    collection_open=collection_open,
    publish_immediately=publish_immediately,
    consent_text=consent_text,
    consent_version=consent_version,
)
curator_app = build_curator_app(data_dir)
application = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

# Mount the protected route before the public root route so it cannot be shadowed.
application = gr.mount_gradio_app(
    application,
    curator_app,
    path="/admin",
    auth=(curator_username, curator_password),
)
application = gr.mount_gradio_app(
    application,
    public_app,
    path="/",
    allowed_paths=[str(public_audio_dir)],
)


if __name__ == "__main__":
    uvicorn.run(
        application,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "7860")),
        log_level="info",
    )
