"""Rights-gated storage for private and explicitly public community contributions.

Submissions stay pending and are never added to training manifests automatically. External URLs
are recorded for curator review only; this module never requests or downloads linked content.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit


DEFAULT_OUT_DIR = Path("data/community_submissions")
MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_TEXT_CHARS = 10000
MAX_NOTES_CHARS = 2000
ALLOWED_AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"}


class IntakeError(ValueError):
    """A submission or curator action failed validation."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _checked_url(value: str) -> str:
    url = value.strip()
    if not url:
        return ""
    if len(url) > 2048 or any(ord(char) < 32 for char in url):
        raise IntakeError("The source link is invalid or too long.")
    try:
        parsed = urlsplit(url)
    except ValueError as exc:
        raise IntakeError("The source link is not a valid URL.") from exc
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise IntakeError("Source links must be complete http:// or https:// URLs.")
    if parsed.username or parsed.password:
        raise IntakeError("Source links must not contain login credentials.")
    return url


def _atomic_json(path: Path, value: dict) -> None:
    temp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp_path.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temp_path.replace(path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _submission_path(root: Path, submission_id: str) -> Path:
    if len(submission_id) != 32 or any(ch not in "0123456789abcdef" for ch in submission_id):
        raise IntakeError("Invalid submission ID.")
    return root / "submissions" / f"{submission_id}.json"


def _remove_audio(root: Path, record: dict) -> None:
    audio_path = _audio_path(root, record)
    if audio_path and audio_path.exists():
        audio_path.unlink()


def _audio_path(root: Path, record: dict) -> Path | None:
    relative = record.get("audio_file")
    if not relative:
        return None
    audio_path = (root / relative).resolve()
    allowed_roots = {
        (root / "audio").resolve(),
        (root / "public_audio").resolve(),
    }
    if audio_path.parent not in allowed_roots:
        raise IntakeError("Stored audio path is outside the contribution audio folder.")
    return audio_path


def _minimal_tombstone(record: dict, status: str, action_at: str) -> dict:
    return {
        "schema_version": 1,
        "submission_id": record["submission_id"],
        "status": status,
        "submitted_at": record["submitted_at"],
        "action_at": action_at,
        "content_deleted": True,
    }


def submit_contribution(
    *,
    audio_path: str | Path | None = None,
    dialect: str = "",
    tharu_text: str = "",
    nepali_text: str = "",
    source_url: str = "",
    source_notes: str = "",
    permission_confirmed: bool = False,
    research_training_consent: bool = False,
    public_release_opt_in: bool = False,
    publish_immediately: bool = False,
    consent_version: str = "",
    out_dir: str | Path = DEFAULT_OUT_DIR,
) -> tuple[str, str]:
    """Store a pending contribution and return (submission_id, anonymous receipt code)."""
    dialect = dialect.strip()[:100]
    tharu_text = tharu_text.strip()
    nepali_text = nepali_text.strip()
    source_notes = source_notes.strip()
    source_url = _checked_url(source_url)

    if len(tharu_text) > MAX_TEXT_CHARS or len(nepali_text) > MAX_TEXT_CHARS:
        raise IntakeError(f"Text must be no more than {MAX_TEXT_CHARS} characters.")
    if len(source_notes) > MAX_NOTES_CHARS:
        raise IntakeError(f"Source notes must be no more than {MAX_NOTES_CHARS} characters.")

    has_audio = bool(audio_path)
    has_text = bool(tharu_text or nepali_text)
    if not (has_audio or has_text or source_url):
        raise IntakeError("Add a recording, language text, or a source link before submitting.")
    if (has_audio or has_text) and not permission_confirmed:
        raise IntakeError("Confirm that you created this material or have permission to contribute it.")
    if (has_audio or has_text) and not research_training_consent:
        raise IntakeError("Explicit research and model-training consent is required for contributed material.")
    if public_release_opt_in and not (has_audio or has_text):
        raise IntakeError("Public release can only be selected for material you contribute directly.")

    source_audio: Path | None = None
    if has_audio:
        source_audio = Path(audio_path).expanduser()
        if not source_audio.is_file():
            raise IntakeError("The selected audio file could not be found.")
        if source_audio.suffix.lower() not in ALLOWED_AUDIO_SUFFIXES:
            raise IntakeError("Use WAV, MP3, M4A, FLAC, OGG, or WebM audio.")
        size = source_audio.stat().st_size
        if size == 0:
            raise IntakeError("The selected audio file is empty.")
        if size > MAX_AUDIO_BYTES:
            raise IntakeError("Audio files must be 25 MB or smaller.")

    root = Path(out_dir).expanduser()
    submissions_dir = root / "submissions"
    audio_dir = root / "audio"
    submissions_dir.mkdir(parents=True, exist_ok=True)
    if source_audio:
        if publish_immediately and public_release_opt_in:
            audio_dir = root / "public_audio"
        audio_dir.mkdir(parents=True, exist_ok=True)

    submission_id = uuid.uuid4().hex
    receipt_code = secrets.token_urlsafe(18)
    audio_relative: str | None = None
    if source_audio:
        audio_relative = f"{audio_dir.name}/{submission_id}{source_audio.suffix.lower()}"
        shutil.copyfile(source_audio, root / audio_relative)

    status = "published" if publish_immediately and public_release_opt_in else "pending"
    record = {
        "schema_version": 1,
        "submission_id": submission_id,
        "submitted_at": _utc_now(),
        "status": status,
        "dialect": dialect or "unspecified",
        "tharu_text": tharu_text,
        "nepali_text": nepali_text,
        "source_url": source_url,
        "source_notes": source_notes,
        "audio_file": audio_relative,
        "permissions": {
            "permission_confirmed": bool(permission_confirmed),
            "research_training_consent": bool(research_training_consent),
            "public_release_opt_in": bool(public_release_opt_in),
        },
        "consent_version": consent_version.strip()[:100],
        "training_eligible": False,
        "receipt_code_sha256": hashlib.sha256(receipt_code.encode("utf-8")).hexdigest(),
    }
    if status == "published":
        record["published_at"] = _utc_now()
    _atomic_json(submissions_dir / f"{submission_id}.json", record)
    return submission_id, receipt_code


def list_public(out_dir: str | Path = DEFAULT_OUT_DIR) -> list[dict]:
    """Return only material explicitly opted into immediate public release."""
    root = Path(out_dir).expanduser()
    submissions_dir = root / "submissions"
    if not submissions_dir.exists():
        return []

    published = []
    for path in sorted(submissions_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "published":
            continue
        published.append({
            key: record.get(key)
            for key in ("submission_id", "published_at", "dialect", "tharu_text", "nepali_text")
        } | {"has_audio": bool(record.get("audio_file"))})
    return published


def get_public_contribution(
    submission_id: str,
    out_dir: str | Path = DEFAULT_OUT_DIR,
) -> dict:
    """Return public-safe fields for one published contribution, including its validated audio path."""
    root = Path(out_dir).expanduser()
    record_path = _submission_path(root, submission_id)
    if not record_path.is_file():
        raise IntakeError("Published contribution was not found.")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("status") != "published":
        raise IntakeError("Published contribution was not found.")
    audio_path = _audio_path(root, record)
    if audio_path and audio_path.parent != (root / "public_audio").resolve():
        raise IntakeError("Published audio is not in the public audio folder.")
    return {
        key: record.get(key)
        for key in ("submission_id", "published_at", "dialect", "tharu_text", "nepali_text")
    } | {"audio_path": str(audio_path) if audio_path and audio_path.is_file() else None}


def list_pending(out_dir: str | Path = DEFAULT_OUT_DIR) -> list[dict]:
    """Return pending records without receipt-code hashes or local file paths."""
    root = Path(out_dir).expanduser()
    submissions_dir = root / "submissions"
    if not submissions_dir.exists():
        return []

    pending = []
    for path in sorted(submissions_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "pending":
            continue
        pending.append({
            key: record.get(key)
            for key in (
                "submission_id", "submitted_at", "dialect", "tharu_text", "nepali_text",
                "source_url", "source_notes", "permissions", "consent_version",
            )
        } | {"has_audio": bool(record.get("audio_file"))})
    return pending


def review_submission(
    submission_id: str,
    decision: str,
    notes: str = "",
    out_dir: str | Path = DEFAULT_OUT_DIR,
) -> str:
    """Approve for further research review or reject and delete submitted content."""
    if decision not in {"approved", "rejected"}:
        raise IntakeError("Decision must be approved or rejected.")
    if len(notes.strip()) > MAX_NOTES_CHARS:
        raise IntakeError(f"Review notes must be no more than {MAX_NOTES_CHARS} characters.")

    root = Path(out_dir).expanduser()
    record_path = _submission_path(root, submission_id)
    if not record_path.is_file():
        raise IntakeError("Submission was not found.")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("status") != "pending":
        raise IntakeError("Only pending submissions can be reviewed.")

    action_at = _utc_now()
    if decision == "rejected":
        _remove_audio(root, record)
        _atomic_json(record_path, _minimal_tombstone(record, "rejected", action_at))
        return "Rejected. Submitted audio and contribution content were deleted."

    record["status"] = "approved"
    record["reviewed_at"] = action_at
    record["curator_notes"] = notes.strip()
    record["training_eligible"] = False
    _atomic_json(record_path, record)
    return "Approved for further research review. It has not been added to any training corpus."


def withdraw_contribution(
    receipt_code: str,
    out_dir: str | Path = DEFAULT_OUT_DIR,
) -> bool:
    """Delete contribution content when its anonymous receipt code matches."""
    supplied_hash = hashlib.sha256(receipt_code.strip().encode("utf-8")).hexdigest()
    root = Path(out_dir).expanduser()
    submissions_dir = root / "submissions"
    if not submissions_dir.exists():
        return False

    for record_path in submissions_dir.glob("*.json"):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        stored_hash = record.get("receipt_code_sha256", "")
        if not stored_hash or not hmac.compare_digest(supplied_hash, stored_hash):
            continue
        if record.get("status") in {"rejected", "withdrawn"}:
            return False
        _remove_audio(root, record)
        _atomic_json(record_path, _minimal_tombstone(record, "withdrawn", _utc_now()))
        return True
    return False
