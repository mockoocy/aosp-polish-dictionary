"""Downloading SpeakLeash datasets."""

import hashlib
import json
import shutil
from typing import TYPE_CHECKING

import requests
from tqdm import tqdm

if TYPE_CHECKING:
    from datetime import datetime
    from pathlib import Path

BASE = "https://d6t0.c15.e2-2.dev/speakleash-ds-pub/datasets_text/"


def _download(url: str, path: Path) -> None:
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


def fetch_speakleash(dataset: str, dst: Path, now: datetime) -> str:
    """Download one dataset into dst/{data.jsonl.zst, manifest.json, download.json}.

    Files go to <dst>.part first; dst appears only after both downloads succeed,
    and a rerun replaces it. download.json records url, sha256 and fetch time.

    Args:
        dataset: SpeakLeash dataset name, e.g. "plwiki".
        dst: Output directory.
        now: Fetch time for download.json.

    Returns:
        sha256 of data.jsonl.zst.
    """
    dst = dst.resolve()  # a symlink: replace its target, keep it
    tmp = dst.with_name(dst.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    url = f"{BASE}{dataset}.jsonl.zst"
    _download(url, tmp / "data.jsonl.zst")
    _download(f"{BASE}{dataset}.manifest", tmp / "manifest.json")

    with (tmp / "data.jsonl.zst").open("rb") as f:
        sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    record = {
        "url": url,
        "sha256": sha256,
        "fetched_at": now.isoformat(timespec="seconds"),
    }
    (tmp / "download.json").write_text(json.dumps(record, indent=2) + "\n")

    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)
    return sha256
