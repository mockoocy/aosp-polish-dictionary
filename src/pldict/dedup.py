"""Exact deduplication of cleaned documents and long sequences."""

import itertools
from typing import TYPE_CHECKING

import polars as pl
from tqdm import tqdm

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

MIN_CHARS = 60  # shorter sentences are not compared

_IN_LINE = ("doc", "line")
_POSITION = ("doc", "line", "sentence")


def _sentences(docs: pl.LazyFrame) -> pl.LazyFrame:
    """One row per sentence: doc, line, sentence (positions), text."""
    lines = pl.col("text").str.split("\n")
    sentences = pl.col("text").str.replace_all(r"([.!?…]) ", "${1}\n").str.split("\n")
    return (
        docs.select("doc", text=lines)
        .with_columns(line=pl.int_ranges(0, pl.col("text").list.len(), dtype=pl.UInt32))
        .explode("text", "line")
        .with_columns(text=sentences)
        .with_columns(
            sentence=pl.int_ranges(0, pl.col("text").list.len(), dtype=pl.UInt32),
        )
        .explode("text", "sentence")
    )


def _document_keys(docs: pl.LazyFrame) -> pl.LazyFrame:
    """Hash every document: doc, key."""
    return docs.select("doc", key=pl.col("text").hash())


def _sentence_keys(docs: pl.LazyFrame) -> pl.LazyFrame:
    """Hash every long sentence: doc, line, sentence, key."""
    return (
        _sentences(docs)
        .filter(pl.col("text").str.len_chars() >= MIN_CHARS)
        .select(*_POSITION, key=pl.col("text").hash())
    )


def _repeats(keys: pl.LazyFrame) -> pl.LazyFrame:
    """Positions of keys seen before."""
    return keys.filter(~pl.col("key").is_first_distinct()).drop("key")


def _drop_repeats(
    docs: pl.LazyFrame,
    repeated_docs: pl.LazyFrame,
    repeated_sentences: pl.LazyFrame,
) -> pl.LazyFrame:
    """Remove repeated documents and sentences.

    A removed sentence becomes a line break, so its neighbours are not joined.

    Args:
        docs: doc, text and any other columns, which are kept.
        repeated_docs: document indices for the ones to drop.
        repeated_sentences: locations of repeated sequences across the whole corpus.

    Returns:
        docs with the text left, without documents that have nothing left, and
        with repeated_share: the part of the characters that was removed.
    """
    long = pl.col("text").str.len_chars() >= MIN_CHARS
    status = pl.when(long).then(pl.col("repeated"))  # null for short sentences
    after_repeat = status.forward_fill().over(_IN_LINE).fill_null(value=False)
    before_repeat = status.backward_fill().over(_IN_LINE).fill_null(value=False)
    kept = (
        _sentences(docs.join(repeated_docs, on="doc", how="anti"))
        .join(
            repeated_sentences.with_columns(repeated=True),
            on=_POSITION,
            how="left",
            maintain_order="left",
        )
        .with_columns(pl.col("repeated").fill_null(value=False))
        .with_columns(drop=pl.col("repeated") | (~long & after_repeat & before_repeat))
        .with_columns(run=pl.col("drop").cum_sum().over(_IN_LINE))
        .filter(~pl.col("drop"))
        .group_by(*_IN_LINE, "run", maintain_order=True)
        .agg(pl.col("text").str.join(" "))
        .group_by("doc", maintain_order=True)
        .agg(kept=pl.col("text").str.join("\n"))
    )
    left = pl.col("kept").str.len_chars() / pl.col("text").str.len_chars()
    return (
        docs.join(kept, on="doc", maintain_order="left")
        .with_columns(text="kept", repeated_share=1 - left)
        .drop("kept")
    )


def _docs_between(frame: pl.DataFrame, start: int, end: int) -> pl.LazyFrame:
    """Rows with start <= doc < end of a frame sorted by doc."""
    lo, hi = frame["doc"].search_sorted(pl.Series([start, end], dtype=pl.UInt32))
    return frame.slice(lo, hi - lo).lazy()


def dedupe_parts(
    paths: Sequence[Path],
    out_dir: Path,
    *,
    desc: str = "dedupe",
) -> tuple[int, int]:
    """Deduplicate part files as one dataset, in the order given.

    Args:
        paths: Parquet files with a text column; other columns are kept.
        out_dir: Where each part is written, under its own name, with
            repeated_share added.
        desc: Progress bar label.

    Returns:
        Documents and characters left.
    """
    sizes = [pl.scan_parquet(path).select(pl.len()).collect().item() for path in paths]
    # Document numbers run on across parts, so that repeats are found in order.
    starts = list(itertools.accumulate(sizes, initial=0))
    frames = [
        pl.scan_parquet(path).with_row_index("doc", offset=start)
        for path, start in zip(paths, starts, strict=False)
    ]
    repeated_docs = _repeats(pl.concat([_document_keys(f) for f in frames])).collect()
    repeated_sentences = _repeats(
        pl.concat([_sentence_keys(f) for f in frames]),
    ).collect()

    docs = chars = 0
    for path, frame, start, end in tqdm(
        zip(paths, frames, starts, starts[1:], strict=False),
        total=len(paths),
        desc=desc,
    ):
        kept = _drop_repeats(
            frame,
            _docs_between(repeated_docs, start, end),
            _docs_between(repeated_sentences, start, end),
        ).collect()
        kept.drop("doc").write_parquet(out_dir / path.name)
        docs += len(kept)
        chars += int(kept["text"].str.len_chars().sum())
    return docs, chars
