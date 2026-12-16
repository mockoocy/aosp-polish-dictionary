import pytest

from pldict.clean import clean, squeeze_whitespace


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # subtitles
        (r"{c:$8FBC8F}jako kapral {\an1\blur0.5}Klinger", "jako kapral Klinger"),
        # HTML: inline tags vanish, block tags break the line
        ("<b>Ala</b>, ma<br/>kota", "Ala, ma\nkota"),
        ("<a href=\"<<URL>> class='x' title='y'>link</a>", "link"),
        ("Tom &amp; Jerry&nbsp;:)", "Tom & Jerry :)"),
        ("znacznik &lt;b&gt;", "znacznik <b>"),
        # Unicode
        ("z\N{COMBINING DOT ABOVE}aba", "żaba"),
        ("nie\N{SOFT HYPHEN}wiem\N{ZERO WIDTH SPACE}", "niewiem"),
        # whitespace
        (" a\N{NO-BREAK SPACE} b\t\n\n \n\tc\r\n", "a b\nc"),
        ("<p> </p>\n", ""),
    ],
)
def test_repairs_scraping_damage(raw: str, expected: str) -> None:
    assert clean(raw) == expected


@pytest.mark.parametrize(
    "typed",
    [
        "Dobra, ide spac... xD <3 <lol>",
        "Zażółć gęślą jaźń!!! 😂 👨‍👩‍👧",
        "patrz <<URL>> i {to} też",
        "a < b, c > d & e",
    ],
)
def test_keeps_what_people_typed(typed: str) -> None:
    assert clean(typed) == typed


def test_custom_recipe() -> None:
    assert clean("<b>a</b>   b", (squeeze_whitespace, str.upper)) == "<B>A</B> B"
