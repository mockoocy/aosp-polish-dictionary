"""Pure core of counting: counting texts, the meta.json record."""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Self

from pldict import tokenizer

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

# DuckDB column types of unigrams.parquet / bigrams.parquet
UNIGRAMS = {"form": "VARCHAR", "n": "BIGINT", "n_initial": "BIGINT"}
BIGRAMS = {"w1": "VARCHAR", "w2": "VARCHAR", "n": "BIGINT"}


class DataError(Exception):
    """Input data is missing or malformed."""


@dataclass(frozen=True, slots=True)
class CountSettings:
    """Everything that changes the counts."""

    min_count: int = 2  # after the full sum, drop entries counted fewer times


def doc_text(line: bytes, where: str) -> str:
    """Return the text of one JSONL document.

    Args:
        line: One line of a .jsonl file.
        where: Location for the error message, e.g. "00003.jsonl.zst:12".

    Returns:
        The document's "text" field.

    Raises:
        DataError: The line is not a JSON object with a string "text", e.g. because
            a document was cut in half.
    """
    try:
        text = json.loads(line)["text"]
    except (ValueError, KeyError, TypeError) as e:
        msg = f"{where}: not a JSON object with a 'text' field"
        raise DataError(msg) from e
    if not isinstance(text, str):
        msg = f"{where}: 'text' is not a string"
        raise DataError(msg)
    return text


@dataclass(frozen=True, slots=True)
class Counts:
    """Word and bigram counts of some texts."""

    unigrams: Counter[str]  # form as written -> occurrences
    n_initial: Counter[str]  # form -> occurrences as first token of a sentence
    bigrams: Counter[tuple[str, str]]  # (w1, w2) lowercased -> occurrences
    docs: int  # texts counted


def count_texts(texts: Iterable[str]) -> Counts:
    """Tokenize and count texts.

    Args:
        texts: Raw document texts.

    Returns:
        Unigram, sentence-initial and bigram counts of all texts together.
    """
    unigrams: Counter[str] = Counter()
    n_initial: Counter[str] = Counter()
    bigrams: Counter[tuple[str, str]] = Counter()
    docs = 0
    for docs, text in enumerate(texts, 1):  # noqa: B007 - docs is used after the loop
        sents = list(tokenizer.sentences(text))
        uni = list(tokenizer.unigrams(sents))
        unigrams.update(form for form, _ in uni)
        n_initial.update(form for form, first in uni if first)
        bigrams.update(tokenizer.bigrams(sents))
    return Counts(unigrams, n_initial, bigrams, docs)


def unigram_rows(c: Counts) -> Iterator[str]:
    """Return TSV lines matching UNIGRAMS.

    Tokens never contain tabs or newlines.

    Args:
        c: Counts.

    Returns:
        One `form<TAB>n<TAB>n_initial` line per form.
    """
    return (f"{form}\t{n}\t{c.n_initial[form]}\n" for form, n in c.unigrams.items())


def bigram_rows(c: Counts) -> Iterator[str]:
    """Return TSV lines matching BIGRAMS.

    Args:
        c: Counts.

    Returns:
        One `w1<TAB>w2<TAB>n` line per bigram.
    """
    return (f"{a}\t{b}\t{n}\n" for (a, b), n in c.bigrams.items())


@dataclass(frozen=True, slots=True)
class Meta:
    """meta.json of one counts directory."""

    dataset: str
    source: str
    download: dict[str, str]  # download.json of the fetch script
    tokenizer_version: int
    settings: CountSettings
    docs: int
    tokens: int  # before pruning
    unigrams: int  # rows in unigrams.parquet
    bigrams: int  # rows in bigrams.parquet
    tools: dict[str, str]
    created: str

    def to_json(self) -> str:
        """Serialize, deterministically for equal values.

        Returns:
            meta.json contents.
        """
        return json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n"

    @classmethod
    def from_json(cls, text: str) -> Self:
        """Parse meta.json; missing or unknown keys are an error.

        Args:
            text: meta.json contents.

        Returns:
            The record.

        Raises:
            DataError: Not a valid meta.json.
        """
        meta_contents = json.loads(text)
        try:
            return cls(
                **{
                    **meta_contents,
                    "settings": CountSettings(**meta_contents["settings"]),
                },
            )
        except (ValueError, KeyError, TypeError) as e:
            msg = f"bad meta.json: {e}"
            raise DataError(msg) from e
