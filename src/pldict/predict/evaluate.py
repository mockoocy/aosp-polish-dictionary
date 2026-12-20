"""Scores of word suggestions on the whole validation split.

Every word that training would take from the texts (encode.targets: one per CONTEXT
characters, with the same context) is asked with each number of typed letters in
LETTERS shorter than it; 0 letters asks for the next word. Nothing is sampled: every
run reads all of splits/validation.parquet.
"""

from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from tqdm import tqdm

from pldict.predict.encode import targets

if TYPE_CHECKING:
    from pathlib import Path

    from pldict.predictor import WordPredictor

LETTERS = (0, 1, 2, 3)
_SCHEMA = {"source": pl.String, "context": pl.String, "target": pl.String}


def positions(texts: pl.DataFrame) -> pl.DataFrame:
    rng = np.random.default_rng(0)  # targets also draws a typed prefix, unused here
    found = pl.DataFrame(
        [
            (source, context, word)
            for source, text in texts.select("source", "text").iter_rows()
            for context, _, word in targets(text, rng)
        ],
        schema=_SCHEMA,
        orient="row",
    )
    return (
        found.join(pl.DataFrame({"letters": LETTERS}), how="cross")
        .filter(pl.col("target").str.len_chars() > pl.col("letters"))
        .with_columns(typed=pl.col("target").str.slice(0, pl.col("letters")))
        .select("source", "letters", "context", "typed", "target")
    )


def tally(suggested: pl.DataFrame) -> pl.DataFrame:
    """Per source and letters: positions, and sums of top1, top3 and reciprocal rank.

    Only the first 3 suggestions count, and case is ignored.
    """
    target = pl.col("target").str.to_lowercase()
    top = pl.col("suggestions").list.head(3).list.eval(pl.element().str.to_lowercase())
    at = [
        (top.list.get(i, null_on_oob=True) == target).fill_null(value=False)
        for i in range(3)
    ]
    return suggested.group_by("source", "letters").agg(
        positions=pl.len(),
        top1=at[0].sum(),
        top3=pl.any_horizontal(at).sum(),
        rr=pl.sum_horizontal(
            h.cast(pl.Float64) / (i + 1) for i, h in enumerate(at)
        ).sum(),
    )


def summary(tallies: pl.DataFrame) -> pl.DataFrame:
    """top1, top3 and MRR per source and letters."""
    sums = [pl.col(c).sum() for c in ("positions", "top1", "top3", "rr")]
    per_source = tallies.group_by("source", "letters").agg(sums)
    overall = tallies.group_by("letters").agg(sums).with_columns(source=pl.lit("all"))
    return (
        pl.concat([per_source, overall], how="diagonal")
        .select(
            "source",
            "letters",
            "positions",
            top1=pl.col("top1") / pl.col("positions"),
            top3=pl.col("top3") / pl.col("positions"),
            mrr=pl.col("rr") / pl.col("positions"),
        )
        .sort("source", "letters")
    )


def evaluate(
    predictor: WordPredictor,
    splits: Path,
    *,
    docs: int = 2048,
) -> pl.DataFrame:
    """Scores of the predictor's suggestions at every word of the validation split.

    Args:
        predictor: Asked docs documents' positions at a time.
        splits: Written by make_splits.
        docs: Documents per chunk; only their sums are kept.
    """
    scan = pl.scan_parquet(splits / "validation.parquet").select("source", "text")
    tallies = []
    with tqdm(total=scan.select(pl.len()).collect().item(), unit="doc") as bar:
        for texts in scan.collect_batches(chunk_size=docs):
            asked = positions(texts)
            ideas = predictor.predict(asked["context"], asked["typed"])
            tallies.append(tally(asked.with_columns(suggestions=ideas)))
            bar.update(len(texts))
    return summary(pl.concat(tallies))
