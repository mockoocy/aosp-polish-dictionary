"""Command line."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import duckdb
from tqdm import tqdm

from pldict.counts import CountSettings
from pldict.fetch import fetch_speakleash
from pldict.ops import Runtime, make_counts


def _dataset_dir(p: argparse.ArgumentParser, root: Path, dataset: str) -> Path:
    """Return root/dataset. It gets replaced, so it must sit directly in root."""
    path = root / dataset
    if path.resolve().parent != root.resolve():
        p.error(f"bad dataset name: {dataset!r}")
    return path


def _fetch_speakleash(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Download one SpeakLeash dataset into DATA/DATASET/."""
    dst = _dataset_dir(p, args.data, args.dataset)
    sha256 = fetch_speakleash(args.dataset, dst, datetime.now(UTC))
    print(f"{dst}: sha256={sha256}")


def _make_counts(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Count DATA/DATASET/data.jsonl.zst into counts/DATASET/."""
    out = _dataset_dir(p, Path("counts"), args.dataset)
    if args.workers < 1:
        p.error("--workers must be at least 1")
    with ProcessPoolExecutor(args.workers) as pool:
        rt = Runtime(
            pmap=pool.map,
            connect=lambda spill: duckdb.connect(
                config={"temp_directory": str(spill)},
            ),
            now=lambda: datetime.now(UTC),
            progress=partial(tqdm, unit="part"),
            workers=args.workers,
        )
        src = args.data / args.dataset / "data.jsonl.zst"
        meta = make_counts(src, out, CountSettings(), rt, force=args.force)
    print(
        f"{out}: {meta.docs:,} docs, {meta.tokens:,} tokens, "
        f"{meta.unigrams:,} unigrams, {meta.bigrams:,} bigrams",
    )


def main() -> int:
    """Invoke the tool.

    Returns:
        Exit code.
    """
    p = argparse.ArgumentParser(prog="pldict")
    sub = p.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch_speakleash", help="download one SpeakLeash dataset")
    fetch.add_argument("dataset", help="e.g. plwiki; writes DATA/DATASET/")
    fetch.add_argument("--data", type=Path, default=Path("data"))

    mc = sub.add_parser("make_counts", help="tokenize and count one dataset")
    mc.add_argument("dataset", help="reads DATA/DATASET/data.jsonl.zst")
    mc.add_argument("--data", type=Path, default=Path("data"))
    mc.add_argument("--workers", type=int, default=os.process_cpu_count() or 1)
    mc.add_argument("--force", action="store_true", help="recount even if up to date")

    args = p.parse_args()
    match args.command:
        case "fetch_speakleash":
            _fetch_speakleash(p, args)
        case "make_counts":
            _make_counts(p, args)
    return 0
