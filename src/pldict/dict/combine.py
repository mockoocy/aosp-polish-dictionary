"""Utilities to create input for AOSP dicttool's makedict command.

The format of the .combined files used here is based on the write-up
there: https://codeberg.org/Helium314/aosp-dictionaries#wordlist-information
"""

import json
from typing import TYPE_CHECKING

import polars as pl

from pldict import versions

if TYPE_CHECKING:
    from pathlib import Path

HEADER = """
dictionary=main:pl_pl,locale=pl_PL,description=Polish,date={date},version={version}
""".strip()

UNIGRAM = """word={word},f={freq}""".strip()

BIGRAM = """bigram={word},f={freq}""".strip()

# Latin and Polish letters, with internal ' or - (e-mail, Kennedy'ego)
_LETTERS = "a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ"
_WORD = f"^[{_LETTERS}]+(?:['-][{_LETTERS}]+)*$"
_MAX_WORD_LEN = 40


def _zipf_score(probability: pl.Expr, *, k: int = 9) -> pl.Expr:
    """Generalization of score computed in _zipf_scale.

    The goal is to not only limit oneself to frequency-based probability
    in the context of the corpus, but to also use it for conditional
    probabilities for bigrams.
    """
    return ((probability.log10() + k) * (255 / k)).round().clip(0, 255).cast(pl.UInt8)


def _zipf_scale(
    word_count: pl.Expr,
    n_tokens: int,
    len_vocab: int,
    *,
    k: int = 9,
) -> pl.Expr:
    """Scores a word's frequency using Zipf Scale.

    The Zipf Scale has been introduced in
    https://doi.org/10.1080/17470218.2013.850521
    and is given by the following formula:
    Z = log_10((word_count + 1)/(n_tokens + len_vocab)) + k.
    Where k denotes magnitude that this score may have.
    It also makes the scores follow a particular logarithmic scale where
    as frequent as one in a 100 million gets value of 1,
    1/10 million gets value of 2, 1/million gets a value of 3, etc.
    for choice of k=9.
    Having some fixed value for k (that's not dependent on the corpus size)
    makes the frequency scores also invariant to the corpus size,
    which is a desirable property.

    The score is normalized into [0,255] int range, as this is expected by
    AOSP dicttool.

    Args:
        word_count: absolute count for a particular word.
        n_tokens: number of tokens in the whole corpus.
        len_vocab: number of known words (vocabuary size).

    Returns:
        an int, in range [0,255]. Higher values denote higher frequency.

    """
    return _zipf_score((word_count + 1) / (n_tokens + len_vocab), k=k)


def _combine_unigrams(sources: list[Path], min_count: int = 5) -> pl.DataFrame:
    return (
        pl.scan_parquet(sources)
        .rename({"form": "w1", "n": "n_w1"})
        .group_by("w1")
        .agg(pl.col("n_w1", "n_initial").sum())
        .filter(
            pl.col("n_w1") >= min_count,
            pl.col("w1").str.contains(_WORD),
            pl.col("w1").str.len_chars() <= _MAX_WORD_LEN,
        )
        .collect(engine="streaming")
    )


def _combine_bigrams(sources: list[Path], min_count: int = 5) -> pl.DataFrame:
    return (
        pl.scan_parquet(sources)
        .rename({"n": "n_bi"})
        .group_by("w1", "w2")
        .agg(pl.col("n_bi").sum())
        .filter(pl.col("n_bi") >= min_count)
        .collect(engine="streaming")
    )


def _combine_counts(
    counts_dirs: list[Path],
    *,
    min_unigram_count: int = 5,
    min_unigram_f: int = 28,
    min_bigram_count: int = 5,
    max_bigrams_per_word: int = 10,
) -> pl.DataFrame:
    unigram_files = [count_dir / "unigrams.parquet" for count_dir in counts_dirs]
    bigram_files = [count_dir / "bigrams.parquet" for count_dir in counts_dirs]

    print("combining unigram counts...")
    unigrams = _combine_unigrams(unigram_files, min_unigram_count)
    print("combining bigram counts...")

    bigrams = _combine_bigrams(bigram_files, min_bigram_count)

    unigrams_scored = unigrams.select(
        "w1",
        "n_w1",
        f_w1=_zipf_scale(
            pl.col("n_w1"),
            n_tokens=int(unigrams["n_w1"].sum()),
            len_vocab=len(unigrams),
        ),
    ).filter(pl.col("f_w1") >= min_unigram_f)
    print("combining unigrams with bigrams...")
    nexts = (
        bigrams.join(unigrams_scored, on="w1")
        .join(
            unigrams_scored.select(w2="w1", f_w2="f_w1"),
            on="w2",
        )  # gets f_uni for w2
        # so now we have w1, w2, n_w1, n_bi, f_w1, f_w2
        .select(
            "w1",
            "w2",
            "f_w2",
            "n_bi",
            f_bi=_zipf_score(pl.col("n_bi") / pl.col("n_w1")),
        )
        .filter(pl.col("f_bi") > pl.col("f_w2"))
        .drop("f_w2")
        .sort(["w1", "f_bi", "w2"], descending=[False, True, False])
        .group_by("w1", maintain_order=True)
        .head(n=max_bigrams_per_word)
    )
    # left join keeps words without bigrams
    return unigrams_scored.join(nexts, on="w1", how="left").sort(
        ["w1", "f_bi", "w2"],
        descending=[
            False,
            True,
            False,
        ],
    )


def make_combined(
    counts_dirs: list[Path],
    output: Path,
    *,
    date: int,
    version: int = versions.DICT,
) -> None:
    """Write the .combined wordlist built from counts_dirs to output.

    Next to it, with the same name: .json records the datasets used (their
    meta.json) and row counts; .words.parquet (word, f, n) and .nexts.parquet
    (w1, w2, f, n) hold exactly the words and next words the wordlist lists.
    """
    datasets = [json.loads((d / "meta.json").read_text()) for d in counts_dirs]
    print(f"building dict v{version} from:")
    for d in datasets:
        print(f"  {d['dataset']} (counts v{d['tokenizer_version']})")
    table = _combine_counts(counts_dirs)
    rows = table.select("w1", "f_w1", "w2", "f_bi")
    lines = [HEADER.format(date=date, version=version)]
    prev = None
    for w1, f_w1, w2, f_bi in rows.iter_rows():
        if w1 != prev:
            lines.append(" " + UNIGRAM.format(word=w1, freq=f_w1))
            prev = w1
        if w2 is not None:
            lines.append("  " + BIGRAM.format(word=w2, freq=f_bi))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    table.select(word="w1", f="f_w1", n="n_w1").unique(
        "word",
        maintain_order=True,
    ).write_parquet(output.with_suffix(".words.parquet"))
    table.filter(pl.col("w2").is_not_null()).select(
        "w1",
        "w2",
        f="f_bi",
        n="n_bi",
    ).write_parquet(output.with_suffix(".nexts.parquet"))
    output.with_suffix(".json").write_text(
        json.dumps(
            {
                "date": date,
                "version": version,
                "datasets": datasets,
                "words": rows["w1"].n_unique(),
                "bigrams": rows["w2"].count(),  # non-null w2 = bigram lines
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
