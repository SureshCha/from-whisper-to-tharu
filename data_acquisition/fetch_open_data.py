"""Fetch openly-licensed related-language speech data for transfer learning.

Currently wired for OpenSLR Nepali (SLR54 large ASR, SLR43 TTS) — both CC-BY-SA 4.0, the same licence
as this project's planned release, and Nepali is the transfer-learning relative used throughout the
thesis. Downloads into data/related/<corpus>/ with a licence note. These are LARGE (SLR54 is tens of
GB across many shards); run selectively.

This data is for intermediate fine-tuning ONLY — never mixed into the Tharu test set (see
open_data_survey.md).

Usage:
  python -m data_acquisition.fetch_open_data --corpus slr43            # small, good first test
  python -m data_acquisition.fetch_open_data --corpus slr54 --shards 0 1   # pick shards
"""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

# OpenSLR mirrors. SLR54 is split into asr_nepali_0.zip ... asr_nepali_f.zip (hex shards).
OPENSLR = "https://www.openslr.org/resources"
CORPORA = {
    "slr43": {  # Nepali TTS, single archive
        "license": "CC-BY-SA-4.0",
        "files": [f"{OPENSLR}/43/ne_np_female.zip"],
    },
    "slr54": {  # Large Nepali ASR, 16 hex shards
        "license": "CC-BY-SA-4.0",
        "files": [f"{OPENSLR}/54/asr_nepali_{h}.zip" for h in "0123456789abcdef"],
    },
}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch open related-language data (OpenSLR Nepali).")
    ap.add_argument("--corpus", choices=sorted(CORPORA), required=True)
    ap.add_argument("--out", default="data/related")
    ap.add_argument("--shards", nargs="*", type=int,
                    help="for slr54: indices 0-15 of the hex shards to fetch (default: all)")
    args = ap.parse_args()

    spec = CORPORA[args.corpus]
    out_dir = Path(args.out) / args.corpus
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "LICENSE.txt").write_text(
        f"{args.corpus} sourced from OpenSLR under {spec['license']}.\n"
        "Use for transfer learning only; cite OpenSLR. Do NOT mix into the Tharu test set.\n",
        encoding="utf-8")

    files = spec["files"]
    if args.corpus == "slr54" and args.shards:
        files = [files[i] for i in args.shards]

    print(f"{args.corpus} ({spec['license']}): {len(files)} file(s) to fetch")
    for url in files:
        try:
            _download(url, out_dir / Path(url).name)
        except Exception as exc:  # noqa: BLE001
            print(f"  ERROR fetching {url}: {exc}")
    print(f"Done. Unzip into {out_dir}/ and use as an intermediate fine-tuning stage.")


if __name__ == "__main__":
    main()
