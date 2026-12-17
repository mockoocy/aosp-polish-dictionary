"""Train / test / validation split of all corpora, one combined file per split."""

import json
import shutil
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import polars as pl

from pldict import versions
from pldict.build import build
from pldict.corpus import CorpusMeta

if TYPE_CHECKING:
    from pathlib import Path

SPLITS = ("train", "test", "validation")

_ROW_GROUP = 10_000  # documents; later steps can read row groups in parallel


@dataclass(frozen=True, slots=True)
class SplitMeta:
    """meta.json of a splits directory."""

    split_version: int
    train: float
    test: float  # the rest is validation
    seed: int
    corpora: list[CorpusMeta]
    docs: dict[str, int]  # per split
    chars: dict[str, int]


def split_column(*, train: float, test: float, seed: int) -> pl.Expr:
    """Assign the documents of one source to splits, at random but repeatably.

    Exactly round(n * train) documents go to train and round(n * test) to test,
    so that every source is split in the same proportions.
    """
    rank = pl.int_range(pl.len()).shuffle(seed=seed)
    train_end = (pl.len() * train).round()
    test_end = train_end + (pl.len() * test).round()
    return (
        pl.when(rank < train_end)
        .then(pl.lit("train"))
        .when(rank < test_end)
        .then(pl.lit("test"))
        .otherwise(pl.lit("validation"))
    )


def make_splits(  # noqa: PLR0913
    corpus_dirs: list[Path],
    output_dir: Path,
    *,
    train: float,
    test: float,
    seed: int,
    force: bool = False,
) -> SplitMeta:
    """Split corpora into output_dir/{train,test,validation}.parquet + meta.json.

    Each corpus is split on its own; each split holds all corpora, in the order
    given.

    Args:
        corpus_dirs: Directories written by make_corpus.
        output_dir: Splits directory. Replaced if outdated.
        train: Fraction of every corpus for training.
        test: Fraction of every corpus for testing; the rest is validation.
        seed: Of the shuffle; the same seed gives the same splits.
        force: Rebuild even if up to date.

    Returns:
        The record written to meta.json.
    """
    corpora = [
        CorpusMeta(**json.loads((d / "meta.json").read_text())) for d in corpus_dirs
    ]

    def make(out: Path) -> SplitMeta:
        for name in SPLITS:
            (out / name).mkdir()
        docs = dict.fromkeys(SPLITS, 0)
        chars = dict.fromkeys(SPLITS, 0)
        for corpus_dir in corpus_dirs:
            documents = pl.read_parquet(corpus_dir / "data.parquet").with_columns(
                split=split_column(train=train, test=test, seed=seed),
            )
            for name in SPLITS:
                part = documents.filter(pl.col("split") == name).drop("split")
                part.write_parquet(out / name / f"{corpus_dir.name}.parquet")
                docs[name] += len(part)
                chars[name] += int(part["text"].str.len_chars().sum())

        for name in SPLITS:
            parts = [out / name / f"{d.name}.parquet" for d in corpus_dirs]
            pl.scan_parquet(parts).sink_parquet(
                out / f"{name}.parquet",
                row_group_size=_ROW_GROUP,
            )
            shutil.rmtree(out / name)
        return SplitMeta(
            split_version=versions.SPLITS,
            train=train,
            test=test,
            seed=seed,
            corpora=corpora,
            docs=docs,
            chars=chars,
        )

    key = {
        "split_version": versions.SPLITS,
        "train": train,
        "test": test,
        "seed": seed,
        "corpora": [asdict(c) for c in corpora],
    }
    return build(output_dir, key, make, _read_meta, force=force)


def _read_meta(record: dict) -> SplitMeta:
    corpora = [CorpusMeta(**c) for c in record["corpora"]]
    return SplitMeta(**{**record, "corpora": corpora})
