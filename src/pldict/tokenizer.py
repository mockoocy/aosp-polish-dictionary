"""Minimal tokenizer: segmentation only."""

import itertools
import re
import unicodedata
from typing import TYPE_CHECKING

import regex

if TYPE_CHECKING:
    from collections.abc import Iterator

VERSION = 1

_FOLD = str.maketrans(
    {
        # hyphen look-alikes (dashes are left alone)
        "‐": "-",  # noqa: RUF001
        "‑": "-",  # noqa: RUF001
        # apostrophe look-alikes
        "’": "'",  # noqa: RUF001
        "‘": "'",  # noqa: RUF001
        "ʼ": "'",  # noqa: RUF001
    },
)
_GAP = re.compile(r"@|://|^www\.", re.IGNORECASE)
_ENDS_SENTENCE = re.compile(r"[.!?…]+[\"'”»)\]]*$")
_TOKEN = re.compile(r"[^\W_]+(?:['-][^\W_]+)*")
_EMOJI = regex.compile(r"[\p{Extended_Pictographic}\p{Regional_Indicator}]+")

type Token = str | None  # None = gap
type Sentence = tuple[Token, ...]


def _trim(tokens: list[Token]) -> Sentence | None:
    """Drop gaps at both edges of a sentence.

    Args:
        tokens: Tokens of one sentence. Modified in place.

    Returns:
        The remaining tokens, or None if nothing is left.
    """
    while tokens and tokens[0] is None:
        tokens.pop(0)
    while tokens and tokens[-1] is None:
        tokens.pop()
    return tuple(tokens) if tokens else None


def sentences(text: str) -> Iterator[Sentence]:
    """Split text into sentences of tokens.

    Along breaking text into sentences, some words are being ignored.
    These include, e.g. URLs (then a "gap" is yielded).
    Emoji end a sentence like ".".

    Args:
        text: Raw text of one document.

    Yields:
        Sentences with gaps trimmed from the edges. Empty sentences are skipped.
    """
    text = unicodedata.normalize("NFC", text).translate(_FOLD)
    text = _EMOJI.sub(" . ", text)
    for line in text.splitlines():
        current: list[Token] = []
        for chunk in line.split():
            if _GAP.search(chunk):
                current.append(None)
            else:
                current.extend(_TOKEN.findall(chunk))
            if _ENDS_SENTENCE.search(chunk):
                if (s := _trim(current)) is not None:
                    yield s
                current = []
        if (s := _trim(current)) is not None:
            yield s


def unigrams(sents: list[Sentence]) -> Iterator[tuple[str, bool]]:
    """List every token with whether it opens its sentence.

    Args:
        sents: Sentences from `sentences`.

    Yields:
        `(form, is_first)` for every non-gap token: the form as written and
        whether it is the first token of its sentence.
    """
    for s in sents:
        for i, form in enumerate(s):
            if form is not None:
                yield form, i == 0


def bigrams(sents: list[Sentence]) -> Iterator[tuple[str, str]]:
    """Pair adjacent tokens within a sentence, never across a gap.

    Args:
        sents: Sentences from `sentences`.

    Yields:
        `(w1, w2)` lowercased, for every pair of adjacent non-gap tokens.
    """
    for s in sents:
        for a, b in itertools.pairwise(s):
            if a is not None and b is not None:
                yield a.lower(), b.lower()
