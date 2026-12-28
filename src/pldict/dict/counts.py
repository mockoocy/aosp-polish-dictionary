"""Models, functions related to counting :)"""

import itertools
import json
import shutil
import sys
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


class DataError(Exception):
    """Input data is missing or malformed."""


@dataclass(frozen=True, slots=True)
class Meta:
    """meta.json of one counts directory: one source in one split."""

    dataset: str
    split: str
    splits: dict[str, float | str]  # split settings and optional correction fingerprint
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


def count(texts: pl.LazyFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Count the words and bigrams of the text column.

    Returns:
        Unigrams (form as written, n, n_initial: times it opens a sentence) and
        bigrams (w1, w2 lowercased, n) of adjacent words, not across a gap.
    """
    tokens = tokenizer.tokens(texts)
    sentence = pl.col("sentence")
    unigrams = (
        tokens.filter(pl.col("token").is_not_null())
        .with_columns(first=(sentence != sentence.shift(1)).fill_null(value=True))
        .group_by(form="token")
        .agg(n=pl.len(), n_initial=pl.col("first").sum())
        .cast({"n": pl.Int64, "n_initial": pl.Int64})
    )
    word = pl.col("token").str.to_lowercase()
    bigrams = (
        tokens.select(w1=word, w2=word.shift(-1), same=sentence == sentence.shift(-1))
        .filter("same", pl.col("w1").is_not_null(), pl.col("w2").is_not_null())
        .group_by("w1", "w2")
        .agg(n=pl.len().cast(pl.Int64))
    )
    return tuple(pl.collect_all([unigrams, bigrams]))


def _count_in_batches(
    batches: Iterable[pl.DataFrame],
    counts_dir: Path,
    *,
    desc: str,
) -> int:
    """Count batches into unigrams.parquet and bigrams.parquet.

    Returns:
        Number of texts.
    """
    parts = {"unigrams": counts_dir / "unigrams", "bigrams": counts_dir / "bigrams"}
    for path in parts.values():
        path.mkdir()
    empty = pl.DataFrame(schema={"text": pl.String})  # keeps the schema if no texts
    n_docs = 0
    with tqdm(unit="doc", desc=desc) as bar:
        for i, batch in enumerate(itertools.chain([empty], batches)):
            for path, frame in zip(parts.values(), count(batch.lazy()), strict=True):
                frame.write_parquet(path / f"{i:06}.parquet")
            n_docs += len(batch)
            bar.update(len(batch))

    pl.scan_parquet(parts["unigrams"]).group_by("form").sum().sink_parquet(
        counts_dir / "unigrams.parquet",
    )
    pl.scan_parquet(parts["bigrams"]).group_by("w1", "w2").sum().sink_parquet(
        counts_dir / "bigrams.parquet",
    )
    for path in parts.values():
        shutil.rmtree(path)
    return n_docs


def make_counts(
    splits_dir: Path,
    output_dir: Path,
    *,
    per_batch: int = 5_000,
    force: bool = False,
) -> list[Meta]:
    """Count every source of every split into output_dir/<split>/<source>/.

    Each directory gets unigrams.parquet, bigrams.parquet and meta.json; it is
    skipped if its meta.json matches the counts version, the split settings and
    the source's corpus.

    Args:
        splits_dir: Written by make_splits.
        output_dir: Counts root.
        per_batch: Documents counted at once; polars uses every core on each.
        force: Recount even if up to date.

    Returns:
        Metadata of every counts directory.
    """
    split_meta = json.loads((splits_dir / "meta.json").read_text())
    settings = {k: split_meta[k] for k in ("split_version", "train", "test", "seed")}
    if "correction" in split_meta:
        settings["correction"] = split_meta["correction"]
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
            docs = _count_in_batches(texts, out, desc=f"{split}/{corpus.dataset}")
            unigrams = pl.read_parquet(out / "unigrams.parquet", columns=["n"])
            bigrams = pl.scan_parquet(out / "bigrams.parquet").select(pl.len())
            return Meta(
                dataset=corpus.dataset,
                split=split,
                splits=settings,
                corpus=corpus,
                tokenizer_version=versions.COUNTS,
                docs=docs,
                tokens=unigrams["n"].sum(),
                unigrams=len(unigrams),
                bigrams=bigrams.collect().item(),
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
