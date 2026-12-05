#!/usr/bin/env python3
"""Download one SpeakLeash dataset with its manifest and a provenance record.

Writes OUT/DATASET/{data.jsonl.zst, manifest.json, download.json}.
Files go to OUT/DATASET.part first; the final directory appears only after
both downloads succeed, and a rerun replaces it.

Examples:
  scripts/fetch_speekleash.py plwiki
  scripts/fetch_speekleash.py forum_kfd_corpus --out data/

"""

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import requests
from tqdm import tqdm

BASE = "https://d6t0.c15.e2-2.dev/speakleash-ds-pub/datasets_text/"


def download(url: str, path: Path) -> None:
    """Save url to path, in chunks so a multi-GB file never sits in memory."""
    with requests.get(url, stream=True, timeout=60) as r, path.open("wb") as f:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0)) or None  # None: bar w/o ETA
        with tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=path.name,
        ) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))


def main() -> None:
    """Parse args, download into OUT/DATASET.part, then move it into place."""
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("dataset", nargs="?", default="plwiki")
    p.add_argument("--out", type=Path, default=Path("downloads"))

    args = p.parse_args()
    ds: str = args.dataset
    out: Path = args.out
    tmp, dst = out / f"{ds}.part", out / ds
    if dst.resolve().parent != out.resolve():
        p.error(f"bad dataset name: {ds!r}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    url = f"{BASE}{ds}.jsonl.zst"
    fetched_at = datetime.now(UTC).isoformat(timespec="seconds")
    download(url, tmp / "data.jsonl.zst")
    download(f"{BASE}{ds}.manifest", tmp / "manifest.json")

    with (tmp / "data.jsonl.zst").open("rb") as f:
        sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    record = {"url": url, "sha256": sha256, "fetched_at": fetched_at}

    (tmp / "download.json").write_text(json.dumps(record, indent=2) + "\n")
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)
    print(f"{dst}  sha256={sha256}")  # noqa: T201


if __name__ == "__main__":
    main()
