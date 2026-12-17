"""Downloading SpeakLeash datasets."""

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import requests
from tqdm import tqdm

from pldict.build import build

if TYPE_CHECKING:
    from datetime import datetime
    from pathlib import Path

BASE = "https://d6t0.c15.e2-2.dev/speakleash-ds-pub/datasets_text/"


@dataclass(frozen=True, slots=True)
class Download:
    """meta.json of a downloaded dataset."""

    url: str
    sha256: str  # of data.jsonl.zst
    fetched_at: str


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


def fetch_speakleash(dataset: str, dst: Path, now: datetime) -> Download:
    """Download one dataset into dst/{data.jsonl.zst, manifest.json, meta.json}.

    Always downloads; a rerun replaces dst once both downloads succeed.

    Args:
        dataset: SpeakLeash dataset name, e.g. "plwiki".
        dst: Output directory.
        now: Fetch time for meta.json.

    Returns:
        The record written to meta.json.
    """
    url = f"{BASE}{dataset}.jsonl.zst"

    def make(out: Path) -> Download:
        _download(url, out / "data.jsonl.zst")
        _download(f"{BASE}{dataset}.manifest", out / "manifest.json")
        with (out / "data.jsonl.zst").open("rb") as f:
            sha256 = hashlib.file_digest(f, "sha256").hexdigest()
        return Download(url, sha256, now.isoformat(timespec="seconds"))

    return build(dst, {}, make, lambda d: Download(**d), force=True)
