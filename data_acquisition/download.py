"""Rights-gated audio downloader for the Tharu corpus.

Reads a sources CSV where EVERY row must declare a `license` you have verified, downloads the audio
with yt-dlp, normalises it to 16 kHz mono WAV (pipeline Stage 1), and writes a provenance + licence
manifest. Rows without a verified licence are REFUSED, not downloaded — by design.

This tool does not find or judge sources for you. You are responsible for ensuring each URL is
something you may lawfully download and (per the thesis) redistribute under the project's licence.
Copyrighted broadcast/streaming content is NOT a valid input unless you hold explicit permission.

Usage:
  python -m data_acquisition.download --sources data_acquisition/sources.csv --out data/raw
Requires: yt-dlp and ffmpeg on PATH.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

# Licence strings we accept as "you have established a right". Anything else (blank, UNKNOWN, or a
# bare copyright) is refused. This is intentionally allow-list, not deny-list.
ACCEPTED_LICENSES = {
    "cc0", "cc-by-4.0", "cc-by-sa-4.0", "cc-by-nc-4.0", "cc-by-nc-sa-4.0",
    "public-domain", "permission-granted", "own-recording",
}


def _check_tools() -> None:
    missing = [t for t in ("yt-dlp", "ffmpeg") if shutil.which(t) is None]
    if missing:
        raise RuntimeError(f"Required tool(s) not on PATH: {', '.join(missing)}")


def _normalise(src: Path, dst: Path, sr: int = 16000) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(src), "-ac", "1", "-ar", str(sr), "-sample_fmt", "s16", str(dst)],
        check=True, capture_output=True,
    )


def _download_one(url: str, work: Path) -> Path:
    """Download bestaudio to work/ and return the path to the downloaded media file."""
    out_tmpl = str(work / "%(id)s.%(ext)s")
    subprocess.run(
        ["yt-dlp", "-x", "--audio-format", "wav", "--no-playlist", "-o", out_tmpl, url],
        check=True, capture_output=True,
    )
    files = sorted(work.glob("*.wav"))
    if not files:
        raise RuntimeError(f"yt-dlp produced no audio for {url}")
    return files[-1]


def load_sources(path: str | Path) -> List[Dict[str, str]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if not r.get("url") or r["url"].lstrip().startswith("#"):
                continue
            rows.append(r)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Rights-gated corpus downloader (licence-required).")
    ap.add_argument("--sources", default="data_acquisition/sources.csv")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--sample-rate", type=int, default=16000)
    ap.add_argument("--dry-run", action="store_true", help="validate licences only; download nothing")
    args = ap.parse_args()

    rows = load_sources(args.sources)
    if not rows:
        raise SystemExit(f"No usable rows in {args.sources}")

    accepted, refused = [], []
    for r in rows:
        lic = (r.get("license") or "").strip().lower()
        (accepted if lic in ACCEPTED_LICENSES else refused).append(r)

    print(f"{len(accepted)} row(s) with a verified licence; {len(refused)} REFUSED.")
    for r in refused:
        print(f"  REFUSED (licence='{r.get('license','')}'): {r['url']}")
    if args.dry_run:
        print("Dry run — nothing downloaded.")
        return
    if not accepted:
        raise SystemExit("Nothing to download: no row has an accepted licence.")

    _check_tools()
    out_dir = Path(args.out)
    work = out_dir / "_work"
    work.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "provenance.jsonl"

    n = 0
    with manifest_path.open("a", encoding="utf-8") as mf:
        for r in accepted:
            src_type = (r.get("source_type") or "misc").strip().lower()
            dest_dir = out_dir / src_type
            dest_dir.mkdir(parents=True, exist_ok=True)
            try:
                raw = _download_one(r["url"], work)
                stem = raw.stem
                final = dest_dir / f"{stem}.16k.wav"
                _normalise(raw, final, args.sample_rate)
                raw.unlink(missing_ok=True)
            except subprocess.CalledProcessError as exc:
                print(f"  ERROR downloading {r['url']}: {exc}")
                continue
            record = {
                "url": r["url"],
                "license": r["license"],
                "attribution": r.get("attribution", ""),
                "source_type": src_type,
                "dialect": r.get("dialect", ""),
                "speaker_id": r.get("speaker_id", ""),
                "consent_ref": r.get("consent_ref", ""),
                "file": str(final),
                "downloaded_utc": datetime.now(timezone.utc).isoformat(),
            }
            mf.write(json.dumps(record, ensure_ascii=False) + "\n")
            n += 1
            print(f"  saved {final}  [{r['license']}]")

    shutil.rmtree(work, ignore_errors=True)
    print(f"\nDownloaded {n} file(s). Provenance + licence log: {manifest_path}")
    print("Next: transcribe (Stage 4 bootstrap + bilingual review), then add rows to data/metadata.csv.")


if __name__ == "__main__":
    main()
