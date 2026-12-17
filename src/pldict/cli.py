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
from pldict.split import SPLITS, make_splits


def _fetch_speakleash(
    data_dir: Path,
    dataset_name: str,
) -> None:
    """Download one SpeakLeash dataset into DATA/DATASET/."""
    dst = data_dir / dataset_name
    download = fetch_speakleash(dataset_name, dst, datetime.now().astimezone())
    print(f"fetched {dataset_name} into {dst}\n sha256={download.sha256}")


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

    sp = sub.add_parser("make_splits", help="split all corpora into train/test/val")
    sp.add_argument("corpora", type=Path, nargs="+", help="e.g. corpus/*/")
    sp.add_argument("--train", type=float, default=0.9, help="fraction of each corpus")
    sp.add_argument("--test", type=float, default=0.05, help="the rest is validation")
    sp.add_argument("--seed", type=int, default=0, help="of the shuffle")
    sp.add_argument("--output-dir", type=Path, default=Path("splits"))
    sp.add_argument("--force", action="store_true", help="rebuild if up to date")

    mc = sub.add_parser("make_counts", help="count words of every split and source")
    mc.add_argument(
        "splits",
        type=Path,
        nargs="?",
        default=Path("splits"),
        help="written by make_splits; writes OUTPUT_DIR/<split>/<source>/",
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
    comb.add_argument("counts", type=Path, nargs="+", help="e.g. counts/train/*/")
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
        case "make_splits":
            if not (args.train > 0 and args.test >= 0 and args.train + args.test <= 1):
                parser.error("need 0 < --train, 0 <= --test, --train + --test <= 1")
            meta = make_splits(
                args.corpora,
                args.output_dir,
                train=args.train,
                test=args.test,
                seed=args.seed,
                force=args.force,
            )
            for name in SPLITS:
                print(
                    f"{args.output_dir / name}.parquet: splits v{meta.split_version}, "
                    f"{meta.docs[name]} documents, {meta.chars[name] / 1e6:.0f}M chars",
                )
        case "make_counts":
            for meta in make_counts(
                args.splits,
                args.output_dir,
                max_workers=args.workers,
                force=args.force,
                per_batch=args.per_batch,
            ):
                print(
                    f"{args.output_dir / meta.split / meta.dataset}: "
                    f"counts v{meta.tokenizer_version}, {meta.docs} documents, "
                    f"{meta.tokens} tokens",
                )
        case "combine":
            output = args.output_dir / "main_pl.combined"
            date = datetime.now().astimezone()
            make_combined(args.counts, output, date=int(date.timestamp()))
            print(f"Wrote {output}")
    return 0
