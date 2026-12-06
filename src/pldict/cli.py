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
from pldict.ops import Runtime, make_counts


def main() -> int:
    """Invoke the tool.

    Returns:
        Exit code.
    """
    p = argparse.ArgumentParser(prog="pldict")
    sub = p.add_subparsers(dest="command", required=True)
    mc = sub.add_parser("make_counts", help="tokenize and count one dataset")
    mc.add_argument("dataset", help="reads DATA/DATASET/data.jsonl.zst")
    mc.add_argument("--data", type=Path, default=Path("data"))
    mc.add_argument("--workers", type=int, default=os.process_cpu_count() or 1)
    mc.add_argument("--force", action="store_true", help="recount even if up to date")
    args = p.parse_args()

    counts = Path("counts")
    out = counts / args.dataset
    # out gets replaced, so it must sit directly in counts/ (no "..", "a/b", "")
    if out.resolve().parent != counts.resolve():
        p.error(f"bad dataset name: {args.dataset!r}")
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
    return 0
