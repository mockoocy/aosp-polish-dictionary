import polars as pl
import pytest

from pldict.dict.counts import count
from pldict.dict.tokenizer import tokens

GAP = None  # gap


def sentences(text: str) -> list[tuple[str | None, ...]]:
    """Tokens of each sentence, with gaps trimmed from the edges."""
    frame = tokens(pl.LazyFrame({"text": [text]})).collect()
    out = []
    for _, group in frame.group_by("sentence", maintain_order=True):
        toks = group["token"].to_list()
        while toks and toks[0] is None:
            toks.pop(0)
        while toks and toks[-1] is None:
            toks.pop()
        if toks:
            out.append(tuple(toks))
    return out


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Ala ma kota. Kot ma Alę!", [("Ala", "ma", "kota"), ("Kot", "ma", "Alę")]),
        (
            "Wysłałem SMS-a do Kennedy’ego",  # noqa: RUF001
            [("Wysłałem", "SMS-a", "do", "Kennedy'ego")],
        ),
        (
            "e‑mail i biało-czerwony",  # noqa: RUF001
            [("e-mail", "i", "biało-czerwony")],
        ),
        ("patrz https://example.com/a.html super", [("patrz", GAP, "super")]),
        ("pisz na jan@example.com albo dzwoń", [("pisz", "na", GAP, "albo", "dzwoń")]),
        ("@marek Cześć", [("Cześć",)]),
        ("#pogoda pada", [("pogoda", "pada")]),  # hashtag word kept
        ("kosztuje 1.5 tys.", [("kosztuje", "1", "5", "tys")]),
        ("linia 1\nlinia 2", [("linia", "1"), ("linia", "2")]),
        ("lecę😂 dzięki", [("lecę",), ("dzięki",)]),
        ("Polska 🇵🇱 górą", [("Polska",), ("górą",)]),
        ("gramy ♪ dalej", [("gramy",), ("dalej",)]),
        ("😂😂😂", []),
        ("... !!! ", []),
        ("", []),
    ],
)
def test_sentences(text: str, expected: str) -> None:
    assert sentences(text) == expected


def test_sentences_do_not_run_across_documents() -> None:
    frame = tokens(pl.LazyFrame({"text": ["Ala ma", "kota"]})).collect()
    assert frame["sentence"].n_unique() == 2  # noqa: PLR2004


def test_unigrams_keep_case_and_sentence_start() -> None:
    unigrams, _ = count(pl.LazyFrame({"text": ["Ala ma Kota. ale @marek Ala"]}))
    assert unigrams.sort("form").rows() == [
        ("Ala", 2, 1),
        ("Kota", 1, 0),
        ("ale", 1, 1),
        ("ma", 1, 0),
    ]


def test_bigrams_skip_gaps_and_sentence_ends() -> None:
    texts = pl.LazyFrame({"text": ["Ala Ma kota. Kot patrz https://x.pl tam"]})
    _, bigrams = count(texts)
    assert bigrams.sort("w1", "w2").rows() == [
        ("ala", "ma", 1),
        ("kot", "patrz", 1),
        ("ma", "kota", 1),
    ]
