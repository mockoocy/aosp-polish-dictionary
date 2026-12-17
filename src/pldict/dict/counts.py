"""Models, functions related to counting :)"""

import itertools
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from importlib.metadata import version
from typing import TYPE_CHECKING, Self

import polars as pl
from tqdm import tqdm

from pldict import versions
from pldict.build import build
from pldict.corpus import CorpusMeta
from pldict.dict import tokenizer
from pldict.split import SPLITS

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

_UNIGRAMS = {"form": pl.String, "n": pl.Int64, "n_initial": pl.Int64}
_BIGRAMS = {"bigram": pl.String, "n": pl.Int64}


class DataError(Exception):
    """Input data is missing or malformed."""


@dataclass(frozen=True, slots=True)
class Meta:
    """meta.json of one counts directory: one source in one split."""

    dataset: str
    split: str
    splits: dict[str, float]  # split_version, train, test, seed of splits/meta.json
    corpus: CorpusMeta  # meta.json of the dataset's corpus
    tokenizer_version: int  # versions.COUNTS
    docs: int
    tokens: int
    unigrams: int
    bigrams: int
    tools: dict[str, str]

    @classmethod
    def from_record(cls, record: dict) -> Self:
        """Parse a loaded meta.json.

        Args:
            record: meta.json contents.

        Returns:
            The record.

        Raises:
            DataError: Not a valid meta.json.
        """
        try:
            return cls(**{**record, "corpus": CorpusMeta(**record["corpus"])})
        except (ValueError, KeyError, TypeError) as e:
            msg = f"bad meta.json: {e}"
            raise DataError(msg) from e


@dataclass(frozen=True, slots=True)
class PartialCounts:
    unigram_counts: Counter
    bigram_counts: Counter
    initial_counts: Counter
    n_docs: int


def _count_batch(texts: list[str]) -> PartialCounts:
    unigram_counts = Counter[str]()
    bigram_counts = Counter[str]()
    initial_counts = Counter[str]()
    for text in texts:
        for sentence in tokenizer.sentences(text):
            for form, is_initial in tokenizer.unigrams(sentence):
                unigram_counts[form] += 1
                if is_initial:
                    initial_counts[form] += 1
            bigram_counts.update(tokenizer.bigrams(sentence))
    return PartialCounts(
        n_docs=len(texts),
        unigram_counts=unigram_counts,
        bigram_counts=bigram_counts,
        initial_counts=initial_counts,
    )


def _count_in_batches(
    batches: Iterable[list[str]],
    *,
    desc: str,
    max_workers: int,
) -> PartialCounts:
    """Count batches of texts in parallel and sum the results."""
    with (
        ProcessPoolExecutor(max_workers=max_workers) as pool,
        tqdm(unit="doc", desc=desc) as bar,
    ):
        unigram_counts = Counter[str]()
        bigram_counts = Counter[str]()
        initial_counts = Counter[str]()
        n_docs = 0
        for partial in pool.map(_count_batch, batches, buffersize=2 * max_workers):
            unigram_counts.update(partial.unigram_counts)
            bigram_counts.update(partial.bigram_counts)
            initial_counts.update(partial.initial_counts)
            n_docs += partial.n_docs
            bar.update(partial.n_docs)

    return PartialCounts(
        unigram_counts=unigram_counts,
        bigram_counts=bigram_counts,
        initial_counts=initial_counts,
        n_docs=n_docs,
    )


def _write_counts(counts_dir: Path, counts: PartialCounts) -> None:
    """Write unigrams.parquet and bigrams.parquet."""
    unigrams = counts.unigram_counts
    pl.DataFrame(
        {
            "form": list(unigrams.keys()),
            "n": list(unigrams.values()),
            "n_initial": [counts.initial_counts[word] for word in unigrams],
        },
        schema=_UNIGRAMS,
    ).write_parquet(counts_dir / "unigrams.parquet")

    bigrams = counts.bigram_counts
    (
        pl.DataFrame(
            {"bigram": list(bigrams.keys()), "n": list(bigrams.values())},
            schema=_BIGRAMS,
        )
        .select(
            pl.col("bigram").str.split_exact(" ", 1).struct.rename_fields(("w1", "w2")),
            pl.col("n"),
        )
        .unnest("bigram")
    ).write_parquet(counts_dir / "bigrams.parquet")


def make_counts(
    splits_dir: Path,
    output_dir: Path,
    *,
    max_workers: int = 6,
    per_batch: int = 10_000,
    force: bool = False,
) -> list[Meta]:
    """Count every source of every split into output_dir/<split>/<source>/.

    Each directory gets unigrams.parquet, bigrams.parquet and meta.json; it is
    skipped if its meta.json matches the counts version, the split settings and
    the source's corpus.

    Args:
        splits_dir: Written by make_splits.
        output_dir: Counts root.
        max_workers: Max parallel workers.
        per_batch: Documents per worker job.
        force: Recount even if up to date.

    Returns:
        Metadata of every counts directory.
    """
    split_meta = json.loads((splits_dir / "meta.json").read_text())
    settings = {k: split_meta[k] for k in ("split_version", "train", "test", "seed")}
    corpora = [CorpusMeta(**c) for c in split_meta["corpora"]]
    metas = []
    for split, corpus in itertools.product(SPLITS, corpora):
        # defaults bind this iteration's values
        def make(out: Path, split: str = split, corpus: CorpusMeta = corpus) -> Meta:
            texts = (
                pl.scan_parquet(splits_dir / f"{split}.parquet")
                .filter(pl.col("source") == corpus.dataset)
                .select("text")
                .collect_batches(chunk_size=per_batch)
            )
            counts = _count_in_batches(
                (batch["text"].to_list() for batch in texts),
                desc=f"{split}/{corpus.dataset}",
                max_workers=max_workers,
            )
            _write_counts(out, counts)
            return Meta(
                dataset=corpus.dataset,
                split=split,
                splits=settings,
                corpus=corpus,
                tokenizer_version=versions.COUNTS,
                docs=counts.n_docs,
                tokens=counts.unigram_counts.total(),
                unigrams=len(counts.unigram_counts),
                bigrams=len(counts.bigram_counts),
                tools={"python": sys.version.split()[0], "pldict": version("pldict")},
            )

        key = {
            "tokenizer_version": versions.COUNTS,
            "splits": settings,
            "corpus": asdict(corpus),
        }
        out = output_dir / split / corpus.dataset
        metas.append(build(out, key, make, Meta.from_record, force=force))
    return metas
