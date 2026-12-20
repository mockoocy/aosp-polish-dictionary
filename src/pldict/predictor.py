"""Word predictor (some LM or dictionary-based) protocol."""

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import polars as pl


class WordPredictor(Protocol):
    def predict(self, context: pl.Series, typed: pl.Series) -> pl.Series: ...
