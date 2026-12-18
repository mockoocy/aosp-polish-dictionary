"""Evaluation of the word predictions."""

from typing import Annotated

from pathlib import Path

import polars as pl


# they are not really checked
class PositionsSchema:
    prev: pl.String
    target: pl.String
    n: pl.Int64


type Positions = Annotated[pl.LazyFrame, PositionsSchema]


class NextsSchema:
    w1: pl.String
    w2: pl.String
    f: pl.UInt8
    n: pl.Int64


type Nexts = Annotated[pl.LazyFrame, NextsSchema]


def _construct_pairs(count_dirs: list[Path]) -> Positions:
    after_word = pl.scan_parquet(
        [count_dir / "bigrams.parquet" for count_dir in count_dirs],
    ).select(
        prev="w1",
        target="w2",
        n="n",
    )
    sentence_start = pl.scan_parquet(
        [count_dir / "unigrams.parquet" for count_dir in count_dirs],
    ).select(
        prev=pl.lit(None, pl.String),
        target=pl.col("form").str.to_lowercase(),
        n="n_initial",
    )
    return pl.concat([after_word, sentence_start])


def _dictionary_suggestions(
    positions: Positions,
    nexts: Nexts,
    fallback: list[str],
) -> pl.LazyFrame:
    ranked = nexts.group_by("w1").agg(
        nexts=pl.col("w2").sort_by(["f", "n"], descending=[True, True]),
    )
    return (
        positions.join(ranked, left_on="prev", right_on="w1", how="left")
        .with_columns(
            suggestions=pl.concat_list(
                pl.col("nexts").fill_null(pl.lit([], dtype=pl.List(pl.String))),
                pl.lit(fallback, dtype=pl.List(pl.String)),
            )
            .list.unique(maintain_order=True)
            .list.head(3),
        )
        .drop("nexts")
    )


def _dictionary_completions(
    positions: Positions,
    nexts: Nexts,
    words: pl.LazyFrame,
    completion_letters: int,
) -> pl.LazyFrame:
    best = ["f", "n"]
    ranked = nexts.group_by(
        "w1",
        prefix=pl.col("w2").str.slice(0, completion_letters),
    ).agg(nexts=pl.col("w2").sort_by(best, descending=True))
    word = pl.col("word").str.to_lowercase()
    frequent = words.group_by(prefix=word.str.slice(0, completion_letters)).agg(
        frequent=word.sort_by(best, descending=True)
        .unique(maintain_order=True)
        .head(3),
    )
    empty = pl.lit([], dtype=pl.List(pl.String))
    return (
        positions.filter(pl.col("target").str.len_chars() > completion_letters)
        .with_columns(prefix=pl.col("target").str.slice(0, completion_letters))
        .join(
            ranked,
            left_on=["prev", "prefix"],
            right_on=["w1", "prefix"],
            how="left",
        )
        .join(frequent, on="prefix", how="left")
        .with_columns(
            suggestions=pl.concat_list(
                pl.col("nexts").fill_null(empty),
                pl.col("frequent").fill_null(empty),
            )
            .list.unique(maintain_order=True)
            .list.head(3),
        )
        .drop("nexts", "frequent", "prefix")
    )


def _scores(scored: pl.LazyFrame) -> pl.LazyFrame:
    suggestions, target, n = pl.col("suggestions"), pl.col("target"), pl.col("n")
    return scored.select(
        positions=n.sum(),
        top1=(n * (suggestions.list.first() == target)).sum() / n.sum(),
        top3=(n * suggestions.list.contains(target)).sum() / n.sum(),
    )


def evaluate_dictionary(
    dictionary: Path,
    count_dirs: list[Path],
    letters: list[int],
) -> pl.DataFrame:
    """Top-1 and top-3 of a dictionary's suggestions after each number of letters."""
    positions = _construct_pairs(count_dirs)
    nexts = pl.scan_parquet(dictionary.with_suffix(".nexts.parquet"))
    words = pl.scan_parquet(dictionary.with_suffix(".words.parquet"))
    return pl.concat(
        _scores(_dictionary_completions(positions, nexts, words, k))
        .with_columns(letters=pl.lit(k))
        .collect(engine="streaming")
        for k in letters
    ).select("letters", "positions", "top1", "top3")
