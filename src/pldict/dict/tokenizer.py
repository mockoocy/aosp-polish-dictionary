"""Minimal tokenizer: segmentation only, as polars expressions."""

import polars as pl

# hyphen look-alikes (dashes are left alone), apostrophe look-alikes
_FOLD = {"‐": "-", "‑": "-", "’": "'", "‘": "'", "ʼ": "'"}  # noqa: RUF001
_EMOJI = r"[\p{Extended_Pictographic}\p{Regional_Indicator}]+"
_GAP = r"(?i)@|://|^www\."
_ENDS_SENTENCE = r"[.!?…]+[\"'”»)\]]*$"
_WORD = r"[\p{L}\p{N}]+(?:['-][\p{L}\p{N}]+)*"


def tokens(texts: pl.LazyFrame) -> pl.LazyFrame:
    """Split the text column into tokens, one row each, in order.

    Whitespace-separated chunks are split into words; a chunk that looks like
    a URL or an e-mail becomes a gap. A line break, a chunk ending in . ! ? …
    or an emoji ends a sentence.

    Args:
        texts: Has a text column of raw documents.

    Returns:
        sentence: its number, the same for tokens of one sentence;
        token: as written, null for a gap. Gaps may be at sentence edges.
    """
    lines = (
        pl.col("text")
        .str.normalize("NFC")
        .str.replace_many(list(_FOLD), list(_FOLD.values()))
        .str.replace_all(_EMOJI, " . ")
        .str.split("\n")
    )
    after_end = pl.col("ends").shift(1, fill_value=False)
    new_line = pl.col("line") != pl.col("line").shift(1, fill_value=0)
    gap = pl.lit([None], dtype=pl.List(pl.String))
    return (
        texts.select(text=lines)
        .explode("text")
        .with_row_index("line")
        .select("line", chunk=pl.col("text").str.extract_all(r"\S+"))
        .filter(pl.col("chunk").list.len() > 0)
        .explode("chunk")
        .with_columns(ends=pl.col("chunk").str.contains(_ENDS_SENTENCE))
        .select(
            sentence=(after_end | new_line).cum_sum(),
            token=pl.when(pl.col("chunk").str.contains(_GAP))
            .then(gap)
            .otherwise(pl.col("chunk").str.extract_all(_WORD)),
        )
        .filter(pl.col("token").list.len() > 0)
        .explode("token")
    )
