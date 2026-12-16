import pytest

from pldict.dict.tokenizer import bigrams, sentences, unigrams

GAP = None  # gap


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
        ("😂😂😂", []),
        ("... !!! ", []),
    ],
)
def test_sentences(text: str, expected: str) -> None:
    assert list(sentences(text)) == expected


def test_unigrams_keep_case_and_sentence_start() -> None:
    s = list(sentences("Ala ma Kota. ale"))
    assert list(unigrams(s)) == [
        ("Ala", True),
        ("ma", False),
        ("Kota", False),
        ("ale", True),
    ]


def test_bigrams_skip_gaps_and_sentence_ends() -> None:
    s = list(sentences("Ala Ma kota. Kot patrz https://x.pl tam"))
    assert list(bigrams(s)) == [("ala", "ma"), ("ma", "kota"), ("kot", "patrz")]
