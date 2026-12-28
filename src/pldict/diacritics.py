"""Build SGJP correction tables from training counts."""

import hashlib
import json
from bisect import bisect_right
from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl
from tqdm import tqdm

from pldict import versions
from pldict.build import build
from pldict.dict.counts import DataError

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class Meta:
    diacritics_version: int
    sgjp: str
    sgjp_sha256: str
    sources: list[dict]
    unique: int
    ambiguous: int
    triplets: int
    exceptions: int


# Weight of the unigram prior in each smoothed conditional probability.
_ALPHA = 10
_PART_ROWS = 1_000_000_000


def _candidates(words: pl.LazyFrame, sgjp: Path) -> pl.DataFrame:
    """Find SGJP corrections that only add missing Polish diacritics.

    Args:
        words: LazyFrame with one row per lowercase spelling. The training
            schema is `form: String, n: Int64`. Only `form` is required.
        sgjp: Path to the tab-separated SGJP table with a 28-line header.

    Returns:
        DataFrame with schema `form: String, candidates: List(String)`, sorted
        by `form`. Each row contains an input spelling absent from SGJP and
        a nonempty, sorted list of compatible SGJP forms.
    """
    forms = pl.scan_csv(
        sgjp,
        separator="\t",
        skip_lines=28,
        has_header=False,
        quote_char=None,
        infer_schema=False,
    ).select(form=pl.nth(0).str.to_lowercase()).unique()
    key = pl.col("form").str.replace_many(list("ąćęłńóśźż"), list("acelnoszz"))

    def compatible(pair: dict[str, str]) -> bool:
        # Folded words already match. Keep every mark the user supplied.
        return all(
            a.isascii() or a == b
            for a, b in zip(pair["form"], pair["candidate"], strict=True)
        )

    return (
        words.select("form").join(forms, on="form", how="anti")
        .with_columns(key=key)
        .join(forms.select(candidate="form", key=key), on="key")
        .filter(pl.struct("form", "candidate").map_elements(compatible, pl.Boolean))
        .group_by("form").agg(candidates=pl.col("candidate").sort())
        .sort("form").collect(engine="streaming")
    )


def _normalize(
    words: pl.LazyFrame,
    pairs: pl.LazyFrame,
    fixes: pl.DataFrame,
    ambiguous: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return unigram priors and normalized bigrams touching a form or candidate."""
    old, new = fixes["form"], fixes["correction"]

    def fix(name: str) -> pl.Expr:
        return pl.col(name).replace(old, new) if len(old) else pl.col(name)

    priors = (
        words.group_by(form=fix("form")).agg(pl.col("n").sum())
        .select("form", prior=pl.col("n") / pl.col("n").sum())
        .collect(engine="streaming")
    )
    # Include aliases before filtering so no candidate loses incoming or
    # outgoing counts. Other pairs cannot participate in either lookup.
    targets = ambiguous["candidates"].explode().unique()
    aliases = old.filter(new.is_in(targets.implode()))
    relevant = pl.concat([ambiguous["form"], targets, aliases]).implode()
    normalized = (
        pairs.filter(pl.col("w1").is_in(relevant) | pl.col("w2").is_in(relevant))
        .group_by(w1=fix("w1"), w2=fix("w2")).agg(pl.col("n").sum())
        .collect(engine="streaming")
    )
    return priors, normalized


def _weights(
    pairs: pl.DataFrame, ambiguous: pl.DataFrame, priors: pl.DataFrame, side: str,
) -> pl.DataFrame:
    """One row per (form, neighbor), with weights in sorted candidate order."""
    center, neighbor = ("w2", "w1") if side == "left" else ("w1", "w2")
    edges = pairs.select(
        pl.col(center).alias("candidate"), pl.col(neighbor).alias(side), "n",
    )
    # Neighborhoods come from the misspelling. Evidence comes from SGJP forms.
    contexts = (
        edges.select(side, form="candidate")
        .join(ambiguous, on="form")
        .explode("candidates")
        .rename({"candidates": "candidate"})
    )
    prior_word = "candidate" if side == "left" else side
    evidence = (
        contexts.join(edges, on=["candidate", side], how="left")
        .join(priors, left_on=prior_word, right_on="form", how="left")
    )
    weight = pl.col("n").fill_null(0) + _ALPHA * pl.col("prior").fill_null(0)
    if side == "right":
        # A missing (candidate, right) still has the candidate's full denominator.
        totals = edges.group_by("candidate").agg(outgoing=pl.col("n").sum())
        evidence = evidence.join(totals, on="candidate", how="left")
        weight /= pl.col("outgoing").fill_null(0) + _ALPHA
    return evidence.group_by("form", side).agg(
        weight.sort_by("candidate").alias(f"{side}_weights"),
    )


def _defaults(ambiguous: pl.DataFrame, priors: pl.DataFrame) -> pl.DataFrame:
    """Choose the most frequent candidate, keeping the input on a tie."""
    return (
        ambiguous.explode("candidates")
        .join(priors, left_on="candidates", right_on="form", how="left")
        .with_columns(pl.col("prior").fill_null(0))
        .filter(pl.col("prior") == pl.col("prior").max().over("form"))
        .group_by("form")
        .agg(
            correction=pl.when(pl.len() == 1)
            .then(pl.col("candidates").first())
            .otherwise(pl.col("form").first()),
        )
        .sort("form")
    )


def _score(left: pl.DataFrame, right: pl.DataFrame) -> pl.LazyFrame:
    """Maximize P(c | left) P(right | c), keeping ties as explicit no-ops."""
    # The left denominator is constant across candidates. Multiply aligned
    # lists so the self-join produces one row per triplet, not per candidate.
    scores = pl.col("scores")
    winner = pl.col("candidates").list.get(scores.list.arg_max())
    tied = scores.list.max() == scores.list.sort().list.get(-2)
    return (
        left.lazy().join(right.lazy(), on="form")
        .with_columns(scores=pl.col("left_weights") * pl.col("right_weights"))
        .select(
            "left", "form", "right", "default",
            correction=pl.when(tied).then(pl.col("form")).otherwise(winner),
        )
    )


def _triplets(
    pairs: pl.DataFrame, ambiguous: pl.DataFrame, priors: pl.DataFrame,
    defaults: pl.DataFrame,
) -> tuple[list[pl.LazyFrame], int]:
    """Split the join before scoring so each Polars plan fits a UInt32 counter."""
    right = _weights(pairs, ambiguous, priors, "right")
    left = (
        _weights(pairs, ambiguous, priors, "left")
        .join(ambiguous, on="form")
        .join(defaults.rename({"correction": "default"}), on="form")
        .join(right.group_by("form").len("width"), on="form")
    )
    # Each left row produces exactly 'width' rows of the Cartesian product.
    ends = left["width"].cast(pl.UInt64).cum_sum()
    plans = []
    start = count = 0
    while start < len(left):
        stop = max(start + 1, bisect_right(ends, count + _PART_ROWS, lo=start))
        plans.append(_score(left.slice(start, stop - start), right))
        start, count = stop, ends[stop - 1]
    return plans or [_score(left, right)], count


def _write_triplets(plans: list[pl.LazyFrame], path: Path, count: int) -> int:
    """Write contextual overrides and report progress over all scored rows."""
    if len(plans) > 1:
        path.mkdir()
    written = 0
    with tqdm(total=count, desc="Triplets", unit="row", unit_scale=True) as bar:

        def exceptions(batch: pl.DataFrame) -> pl.DataFrame:
            bar.update(batch.height)
            overrides = batch.filter(pl.col("correction") != pl.col("default"))
            return overrides.drop("default")

        schema = dict.fromkeys(["left", "form", "right", "correction"], pl.String)
        for i, plan in enumerate(plans):
            part = path if len(plans) == 1 else path / f"part-{i:03}.parquet"
            plan.map_batches(exceptions, schema=schema, streamable=True).sink_parquet(
                part, engine="streaming",
            )
            written += pl.scan_parquet(part).select(pl.len()).collect().item()
    return written


def make_diacritics(
    counts: Path, sgjp: Path, output_dir: Path, *, force: bool = False,
) -> Meta:
    """Build form and (left, form, right) lookups from combined training counts."""
    dirs = [counts] if (counts / "meta.json").exists() else sorted(
        p.parent for p in counts.glob("*/meta.json")
    )
    sources = [json.loads((p / "meta.json").read_text()) for p in dirs]
    if not sources or any(s["split"] != "train" for s in sources):
        msg = "Expected training counts only"
        raise DataError(msg)
    with sgjp.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    key = {
        "diacritics_version": versions.DIACRITICS,
        "sgjp": sgjp.name,
        "sgjp_sha256": digest,
        "sources": sources,
    }

    def make(out: Path) -> Meta:
        words = (
            pl.scan_parquet([p / "unigrams.parquet" for p in dirs])
            .group_by(form=pl.col("form").str.to_lowercase()).agg(pl.col("n").sum())
        )
        pairs = pl.scan_parquet([p / "bigrams.parquet" for p in dirs])
        with tqdm(total=3, desc="Matching SGJP forms", unit="stage") as bar:
            candidates = _candidates(words, sgjp)
            unique = pl.col("candidates").list.len() == 1
            fixes = candidates.filter(unique).select(
                "form", correction=pl.col("candidates").list.first(),
            )
            fixes.write_parquet(out / "unigrams.parquet")
            ambiguous = candidates.filter(~unique)
            bar.update()

            bar.set_description("Normalizing counts")
            priors, normalized = _normalize(words, pairs, fixes, ambiguous)
            bar.update()

            bar.set_description("Scoring neighbors")
            defaults = _defaults(ambiguous, priors)
            defaults.write_parquet(out / "defaults.parquet")
            plans, count = _triplets(normalized, ambiguous, priors, defaults)
            del normalized, priors
            bar.update()

        written = _write_triplets(plans, out / "triplets.parquet", count)
        return Meta(
            **key, unique=len(fixes), ambiguous=len(ambiguous), triplets=count,
            exceptions=written,
        )

    return build(output_dir, key, make, lambda d: Meta(**d), force=force)
