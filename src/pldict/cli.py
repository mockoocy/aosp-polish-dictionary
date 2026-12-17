"""Command line."""

import argparse
import os
from datetime import datetime
from pathlib import Path

from pldict import versions
from pldict.corpus import make_corpus
from pldict.dict.combine import make_combined
from pldict.dict.counts import make_counts
from pldict.fetch import fetch_speakleash


def _fetch_speakleash(
    data_dir: Path,
    dataset_name: str,
) -> None:
    """Download one SpeakLeash dataset into DATA/DATASET/."""
    dst = data_dir / dataset_name
    sha256 = fetch_speakleash(dataset_name, dst, datetime.now().astimezone())
    print(f"fetched {dataset_name} into {dst}\n {sha256=}")


def main() -> int:
    """Invoke the tool.

    Returns:
        Exit code.
    """
    parser = argparse.ArgumentParser(prog="pldict")
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch_speakleash", help="download one SpeakLeash dataset")
    fetch.add_argument("dataset", help="e.g. plwiki; writes DATA/DATASET/")
    fetch.add_argument("--data", type=Path, default=Path("data"))

    corpus = sub.add_parser("make_corpus", help="filter and clean datasets to parquet")
    corpus.add_argument(
        "datasets",
        type=Path,
        nargs="+",
        help="e.g. data/plwiki. Will write to OUTPUT_DIR/plwiki/",
    )
    corpus.add_argument("--output-dir", type=Path, default=Path("corpus"))
    corpus.add_argument("--workers", type=int, default=os.process_cpu_count() or 1)
    corpus.add_argument("--force", action="store_true", help="rebuild if up to date")

    mc = sub.add_parser("make_counts", help="tokenize and count datasets, one by one")
    mc.add_argument(
        "datasets",
        type=Path,
        nargs="+",
        help="e.g. data/plwiki; writes OUTPUT_DIR/plwiki/",
    )
    mc.add_argument("--output-dir", type=Path, default=Path("counts"))
    mc.add_argument("--workers", type=int, default=os.process_cpu_count() or 1)
    mc.add_argument(
        "--per-batch",
        type=int,
        default=10_000,
        help="documents per worker job",
    )
    mc.add_argument("--force", action="store_true", help="recount even if up to date")

    comb = sub.add_parser("combine", help="combine counts into a .combined wordlist")
    comb.add_argument("counts", type=Path, nargs="+", help="e.g. counts/plwiki")
    comb.add_argument("--output-dir", type=Path, default=Path(f"out/v{versions.DICT}"))

    args = parser.parse_args()
    match args.command:
        case "fetch_speakleash":
            _fetch_speakleash(args.data, args.dataset)
        case "make_corpus":
            for dataset in args.datasets:
                out = args.output_dir / dataset.name
                meta = make_corpus(
                    dataset,
                    out,
                    max_workers=args.workers,
                    force=args.force,
                )
                repeats = 1 - meta.chars / max(meta.chars_before_dedup, 1)
                print(
                    f"{out}: corpus v{meta.corpus_version}, "
                    f"kept {meta.docs} of {meta.docs_read} documents; "
                    f"{repeats:.0%} of {meta.quality} text was repeats",
                )
        case "make_counts":
            for dataset in args.datasets:
                out = args.output_dir / dataset.name
                meta = make_counts(
                    dataset,
                    out,
                    max_workers=args.workers,
                    force=args.force,
                    per_batch=args.per_batch,
                )
                print(f"{out}: counts v{meta.tokenizer_version}")
        case "combine":
            output = args.output_dir / "main_pl.combined"
            date = datetime.now().astimezone()
            make_combined(args.counts, output, date=int(date.timestamp()))
            print(f"Wrote {output}")
    return 0
