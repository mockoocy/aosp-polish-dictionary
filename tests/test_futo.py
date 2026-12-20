import polars as pl
import pytest

from pldict.futo import to_futo_input


@pytest.mark.parametrize(
    ("context", "typed", "expected"),
    [
        ("Ala ma", "ko", "Ala ma <XBU><CHAR_K><CHAR_O><XBC>"),
        ("Kot ma", "A", "Kot ma <XBU><CHAR_A><XBC>"),
        ("Ala ma  ", "", "Ala ma "),
        ("Zażółć gęślą, ", "ja", "Zażółć gęślą, <XBU><CHAR_J><CHAR_A><XBC>"),
        ("Ala ma", "żółw", "Ala ma <XBU><CHAR_W><XBC>"),
        ("\n ma kota", "i", "ma kota <XBU><CHAR_I><XBC>"),
        ("", "ko", "<XBU><CHAR_K><CHAR_O><XBC>"),
        ("  ", "ko", "<XBU><CHAR_K><CHAR_O><XBC>"),
    ],
)
def test_to_futo_input(context: str, typed: str, expected: str) -> None:
    given = pl.DataFrame({"context": [context], "typed": [typed]})
    assert (
        given.select(to_futo_input(pl.col("context"), pl.col("typed"))).item()
        == expected
    )
