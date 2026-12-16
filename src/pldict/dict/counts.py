"""Models, functions related to counting :)"""

import itertools
import json
import sys
from collections import Counter
from compression import zstd
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version
from typing import TYPE_CHECKING

import polars as pl
from tqdm import tqdm

from pldict import versions
from pldict.dict import tokenizer

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


from dataclasses import asdict
from typing import TYPE_CHECKING, Self


class DataError(Exception):
    """Input data is missing or malformed."""


@dataclass(frozen=True, slots=True)
class Meta:
    """meta.json of one counts directory."""

    dataset: str
    source: str
    download: dict[str, str]  # download.json of the fetch script
    tokenizer_version: int
    docs: int
    tokens: int
    unigrams: int
    bigrams: int
    tools: dict[str, str]

    def to_json(self) -> str:
        """Serialize.

        Returns:
            meta.json contents.
        """
        return json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n"

    @classmethod
    def from_json(cls, text: str) -> Self:
        """Parse meta.json.

        Args:
            text: meta.json contents.

        Returns:
            The record.

        Raises:
            DataError: Not a valid meta.json.
        """
        meta_contents = json.loads(text)
        try:
            return cls(
                **meta_contents,
            )
        except (ValueError, KeyError, TypeError) as e:
            msg = f"bad meta.json: {e}"
            raise DataError(msg) from e


@dataclass(frozen=True, slots=True)
class PartialCounts:
    unigram_counts: Counter
    bigram_counts: Counter
    initial_counts: Counter
    n_docs: int


@dataclass(frozen=True, slots=True)
class Totals:
    """What counting produced."""

    docs: int
    tokens: int
    unigrams: int  # rows in unigrams.parquet
    n_initial: int  # or n_sentences
    bigrams: int  # rows in bigrams.parquet

    @classmethod
    def from_counts(cls, counts: PartialCounts) -> Self:
        return Totals(
            docs=counts.n_docs,
            tokens=counts.unigram_counts.total(),
            unigrams=len(counts.unigram_counts),
            bigrams=len(counts.bigram_counts),
            n_initial=len(counts.initial_counts),
        )


def _write_meta(
    src: Path,
    out: Path,
    *,
    totals: Totals,
) -> Meta:
    """Writes out a metadata file for the counts.

    The goal is to provide some kind of provenance for the computed counts.
    Includes overall information about count of included uni/bi-grams,
    parsed documents, input dataset, etc.


    Args:
        src: path to the file containing the dataset.
        out: path to the file containing the counts for the dataset.
        totals: data regarding counts of docs, ngrams, tokens.

    Returns:
        The metadata as a dataclass.
    """
    meta = Meta(
        dataset=out.name,
        source=str(src),
        download=json.loads((src.parent / "download.json").read_text()),
        tokenizer_version=versions.COUNTS,
        docs=totals.docs,
        tokens=totals.tokens,
        unigrams=totals.unigrams,
        bigrams=totals.bigrams,
        tools={
            "python": sys.version.split()[0],
            "pldict": version("pldict"),
        },
    )
    (out / "meta.json").write_text(meta.to_json())
    return meta


def _stream_zstd(archive: Path, *, per_batch: int = 10_000) -> Generator[list[bytes]]:
    with zstd.open(archive) as stream:
        while batch := list(itertools.islice(stream, per_batch)):
            yield batch


def _count_batch(batch: list[bytes]) -> PartialCounts:
    unigram_counts = Counter[str]()
    bigram_counts = Counter[str]()
    initial_counts = Counter[str]()
    n_docs = 0
    for line in batch:
        document = json.loads(line)
        # SpeakLeash quality label; LOW is mostly boilerplate (e.g. empty gowork pages)
        if document.get("meta", {}).get("quality") == "LOW":
            continue
        n_docs += 1
        for sentence in tokenizer.sentences(document["text"]):
            for form, is_initial in tokenizer.unigrams(sentence):
                unigram_counts[form] += 1
                if is_initial:
                    initial_counts[form] += 1
            bigram_counts.update(tokenizer.bigrams(sentence))
    return PartialCounts(
        n_docs=n_docs,
        unigram_counts=unigram_counts,
        bigram_counts=bigram_counts,
        initial_counts=initial_counts,
    )


def _count_in_batches(
    archive: Path,
    *,
    max_workers: int = 6,
    per_batch: int = 10_000,
) -> PartialCounts:
    """Start multiple counting jobs for document batches.

    Args:
        archive: Path to the data (zstd compressed jsonl).
        max_workers: Max workers for the parallel jobs.
        per_batch: documents per batch.
    """
    with (
        ProcessPoolExecutor(max_workers=max_workers) as pool,
        tqdm(unit="doc", desc=archive.parent.name) as bar,
    ):
        partials = pool.map(
            _count_batch,
            _stream_zstd(archive, per_batch=per_batch),
            buffersize=2 * max_workers,
        )
        unigram_counts = Counter[str]()
        bigram_counts = Counter[str]()
        initial_counts = Counter[str]()
        n_docs = 0

        for partial in partials:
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


def _write_counts(
    counts_dir: Path,
    unigram_counts: Counter[str],
    initial_counts: Counter[str],
    bigram_counts: Counter[str],
) -> None:
    """Writes the counts to pair of parquet files.

    The files are unigrams.parquet and bigrams.parquet
    """
    pl.DataFrame(
        {
            "form": list(unigram_counts.keys()),
            "n": list(unigram_counts.values()),
            "n_initial": [initial_counts[word] for word in unigram_counts],
        },
    ).write_parquet(counts_dir / "unigrams.parquet")

    (
        pl.DataFrame(
            {"bigram": list(bigram_counts.keys()), "n": list(bigram_counts.values())},
        )
        .select(
            pl.col("bigram").str.split_exact(" ", 1).struct.rename_fields(("w1", "w2")),
            pl.col("n"),
        )
        .unnest("bigram")
    ).write_parquet(counts_dir / "bigrams.parquet")


def make_counts(
    source_dir: Path,
    output_dir: Path,
    *,
    max_workers: int = 6,
    per_batch: int = 10_000,
    force: bool = False,
) -> Meta:
    """Count one dataset into out/{unigrams.parquet, bigrams.parquet, meta.json}.

    Args:
        source_dir: The dataset's .jsonl.zst.
        output_dir: Counts directory of this dataset.
        max_workers: max parallel workers.
        per_batch: documents per one worker job.
        min_counts: cutoff of least frequent words.
        force: Recount even if up-to-date counts exist.

    Returns:
        Metadata records for counts.

    Raises:
        DataError: An input is missing, empty or malformed.
    """
    if not output_dir.exists():
        output_dir.mkdir(parents=True)
    if not force and (metafile := (output_dir / "meta.json")).exists():
        meta = Meta.from_json(metafile.read_text())
        if meta.tokenizer_version == versions.COUNTS:
            return meta

    data_path = source_dir / "data.jsonl.zst"
    aggregated_counts = _count_in_batches(
        data_path,
        max_workers=max_workers,
        per_batch=per_batch,
    )
    _write_counts(
        output_dir,
        aggregated_counts.unigram_counts,
        aggregated_counts.initial_counts,
        bigram_counts=aggregated_counts.bigram_counts,
    )

    return _write_meta(
        data_path,
        output_dir,
        totals=Totals.from_counts(aggregated_counts),
    )
