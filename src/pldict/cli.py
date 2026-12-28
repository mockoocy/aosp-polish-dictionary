"""Command line."""

import argparse
import os
from datetime import datetime
from pathlib import Path

from pldict import versions
from pldict.corpus import make_corpus
from pldict.correct import correct_splits
from pldict.diacritics import make_diacritics
from pldict.dict.combine import make_combined
from pldict.dict.counts import make_counts
from pldict.dict.evaluate import evaluate_dictionary
from pldict.fetch import fetch_speakleash
from pldict.predict.encode import make_encoded
from pldict.predict.export import export_gguf
from pldict.predict.tokenizer import TokenizerSettings, make_tokenizer
from pldict.split import SPLITS, make_splits


def _fetch_speakleash(
    data_dir: Path,
    dataset_name: str,
) -> None:
    """Download one SpeakLeash dataset into DATA/DATASET/."""
    dst = data_dir / dataset_name
    download = fetch_speakleash(dataset_name, dst, datetime.now().astimezone())
    print(f"fetched {dataset_name} into {dst}\n sha256={download.sha256}")


def _make_corpus(args: argparse.Namespace) -> None:
    for dataset in args.datasets:
        out = args.output_dir / dataset.name
        meta = make_corpus(dataset, out, max_workers=args.workers, force=args.force)
        repeats = 1 - meta.chars / max(meta.chars_before_dedup, 1)
        print(
            f"{out}: corpus v{meta.corpus_version}, "
            f"kept {meta.docs} of {meta.docs_read} documents; "
            f"{repeats:.0%} of {meta.quality} text was repeats",
        )


def _make_splits(args: argparse.Namespace) -> None:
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


def _make_counts(args: argparse.Namespace) -> None:
    for meta in make_counts(
        args.splits,
        args.output_dir,
        force=args.force,
        per_batch=args.per_batch,
    ):
        print(
            f"{args.output_dir / meta.split / meta.dataset}: "
            f"counts v{meta.tokenizer_version}, {meta.docs} documents, "
            f"{meta.tokens} tokens",
        )


def _train_tokenizer(args: argparse.Namespace) -> None:
    out = args.output_dir or Path("tokenizers") / f"spm{args.vocab_size}"
    meta = make_tokenizer(
        args.splits,
        out,
        TokenizerSettings(args.vocab_size, args.min_count),
        threads=args.workers,
        force=args.force,
    )
    print(
        f"{out}: tokenizer v{meta.tokenizer_version}, trained on "
        f"{meta.words} words covering {meta.word_coverage:.2%} of train",
    )
    for source, m in meta.metrics.items():
        print(
            f"  {source:44}{m['tokens_per_word']:7.3f} tokens/word"
            f"{m['byte_share']:9.3%} bytes"
            f"{m['normalized_share']:8.1%} normalized",
        )
    if failures := meta.metrics["all"]["round_trip_failures"]:
        print(f"WARNING: {failures} documents did not decode back to themselves")


def _encode_splits(args: argparse.Namespace) -> None:
    out = args.output_dir or Path("encoded") / args.tokenizer.name
    meta = make_encoded(
        args.splits,
        args.tokenizer,
        out,
        max_workers=args.workers,
        force=args.force,
    )
    for name in SPLITS:
        print(
            f"{out / name}.parquet: encoded v{meta.encoded_version}, "
            f"{meta.count[name]} examples, {meta.dropped[name]} dropped",
        )


def _parser() -> argparse.ArgumentParser:  # noqa: PLR0915 (one statement per option)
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
    mc.add_argument(
        "--per-batch",
        type=int,
        default=5_000,
        help="documents counted at once",
    )
    mc.add_argument("--force", action="store_true", help="recount even if up to date")

    dia = sub.add_parser("make_diacritics", help="build SGJP correction tables")
    dia.add_argument("counts", type=Path, help="counts/train or one dataset in it")
    dia.add_argument("sgjp", type=Path, help="SGJP inflection table (.tab)")
    dia.add_argument("--output-dir", type=Path, default=Path("diacritics"))
    dia.add_argument("--force", action="store_true", help="rebuild if up to date")

    fix = sub.add_parser("correct_splits", help="restore Polish diacritics in splits")
    fix.add_argument("splits", type=Path, nargs="?", default=Path("splits"))
    fix.add_argument("diacritics", type=Path, nargs="?", default=Path("diacritics"))
    fix.add_argument("--output-dir", type=Path, default=Path("splits-corrected"))
    fix.add_argument("--force", action="store_true", help="rebuild if up to date")

    tok = sub.add_parser("train_tokenizer", help="train the keyboard model's tokenizer")
    tok.add_argument("splits", type=Path, nargs="?", default=Path("splits"))
    tok.add_argument("--vocab-size", type=int, default=15008, help="FUTO English's")
    tok.add_argument("--min-count", type=int, default=2, help="drop rarer train words")
    tok.add_argument("--workers", type=int, default=os.process_cpu_count() or 1)
    tok.add_argument("--output-dir", type=Path, help="default: tokenizers/spm<size>")
    tok.add_argument("--force", action="store_true", help="retrain if up to date")

    enc = sub.add_parser("encode_splits", help="encode the splits for model training")
    enc.add_argument("tokenizer", type=Path, help="e.g. tokenizers/spm15008")
    enc.add_argument("--splits", type=Path, default=Path("splits"))
    enc.add_argument("--output-dir", type=Path, help="default: encoded/<tokenizer>")
    enc.add_argument("--workers", type=int, default=os.process_cpu_count() or 1)
    enc.add_argument("--force", action="store_true", help="re-encode if up to date")

    tr = sub.add_parser("train_model", help="pre-train the keyboard model")
    tr.add_argument("encoded", type=Path, help="e.g. encoded/spm15008")
    tr.add_argument("--output-dir", type=Path, default=Path("models/v1"))
    # train.SHAPES, not imported here: train.py loads torch
    tr.add_argument("--shape", choices=("futo", "tiny"), default="futo")
    tr.add_argument("--rows", type=int, default=160, help="windows per step")
    tr.add_argument("--peak-lr", type=float, default=6e-4)
    tr.add_argument("--seed", type=int, default=0, help="of weights and window order")

    comb = sub.add_parser("combine", help="combine counts into a .combined wordlist")
    comb.add_argument("counts", type=Path, nargs="+", help="e.g. counts/train/*/")
    comb.add_argument("--output-dir", type=Path, default=Path(f"out/v{versions.DICT}"))

    ev = sub.add_parser("evaluate_dict", help="score a dictionary's suggestions")
    ev.add_argument("dictionary", type=Path, help="e.g. out/v5-train/main_pl.combined")
    ev.add_argument("counts", type=Path, nargs="+", help="e.g. counts/validation/*/")
    ev.add_argument("--letters", type=int, nargs="+", default=[0, 1, 2, 3])

    gg = sub.add_parser("export_gguf", help="write a trained model as a FUTO GGUF")
    gg.add_argument("model", type=Path, help="e.g. models/v1, written by train_model")
    gg.add_argument("--tokenizer", type=Path, default=Path("tokenizers/spm15008"))
    gg.add_argument(
        "--llama-cpp",
        type=Path,
        default=Path("llama.cpp"),
        help="checkout with convert_hf_to_gguf.py; llama-quantize must be in PATH",
    )
    gg.add_argument("--name", default="Polski v1", help="shown in the keyboard")
    gg.add_argument("--quant", default="Q6_K", help="FUTO's English model is Q6_K")
    return parser


def main() -> int:  # noqa: C901, PLR0912 (one flat case per command)
    """Invoke the tool.

    Returns:
        Exit code.
    """
    parser = _parser()
    args = parser.parse_args()
    match args.command:
        case "fetch_speakleash":
            _fetch_speakleash(args.data, args.dataset)
        case "make_corpus":
            _make_corpus(args)
        case "make_splits":
            if not (args.train > 0 and args.test >= 0 and args.train + args.test <= 1):
                parser.error("need 0 < --train, 0 <= --test, --train + --test <= 1")
            _make_splits(args)
        case "make_counts":
            _make_counts(args)
        case "make_diacritics":
            meta = make_diacritics(
                args.counts, args.sgjp, args.output_dir, force=args.force,
            )
            print(
                f"{args.output_dir}: {meta.unique} unique corrections, "
                f"{meta.ambiguous} ambiguous spellings, "
                f"{meta.exceptions:,} exceptions from {meta.triplets:,} triplets",
            )
        case "correct_splits":
            meta = correct_splits(
                args.splits, args.diacritics, args.output_dir, force=args.force,
            )
            print(f"{args.output_dir}: {sum(meta.docs.values()):,} documents")
        case "train_tokenizer":
            _train_tokenizer(args)
        case "encode_splits":
            _encode_splits(args)
        case "train_model":
            # Only here: torch must not load in other commands' worker processes.
            from pldict.predict.train import train  # noqa: PLC0415

            train(
                args.encoded,
                args.output_dir,
                shape=args.shape,
                rows=args.rows,
                peak_lr=args.peak_lr,
                seed=args.seed,
            )
        case "combine":
            output = args.output_dir / "main_pl.combined"
            date = datetime.now().astimezone()
            make_combined(args.counts, output, date=int(date.timestamp()))
            print(f"Wrote {output}")
        case "evaluate_dict":
            print(evaluate_dictionary(args.dictionary, args.counts, args.letters))
        case "export_gguf":
            out = args.model / f"pl-{args.quant.lower()}.gguf"
            day = datetime.now().astimezone().date()
            export_gguf(
                args.model / "model",
                args.tokenizer / "tokenizer.model",
                args.llama_cpp,
                out,
                name=args.name,
                history=f"{day}: Model created",
                quant=args.quant,
            )
            print(f"Wrote {out}")
    return 0
