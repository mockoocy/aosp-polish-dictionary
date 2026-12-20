"""Utilities related to FUTO keyboard constraints."""

import polars as pl


def to_futo_input(context: pl.Expr, typed: pl.Expr) -> pl.Expr:
    """What the keyboard sends to the model, e.g. Ala ma <XBU><CHAR_K><CHAR_O><XBC>."""
    letters = (
        typed.str.replace_all("[^a-zA-Z]", "")
        .str.to_uppercase()
        .str.replace_all("([A-Z])", "<CHAR_${1}>")
    )
    word = pl.when(typed != "").then("<XBU>" + letters + "<XBC>").otherwise(pl.lit(""))
    context = context.str.strip_chars()
    context = pl.when(context != "").then(context + " ").otherwise(pl.lit(""))
    return context + word
