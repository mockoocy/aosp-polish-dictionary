"""Apply a diacritics model to split documents without changing their layout."""

import hashlib
import json
import unicodedata
from array import array
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING

import polars as pl
import regex
from tqdm import tqdm

from pldict import versions
from pldict.build import build
from pldict.dict.tokenizer import edit_tokens
from pldict.split import SPLITS, SplitMeta

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class CorrectedMeta(SplitMeta):
    correction: str


@dataclass(slots=True)
class Corrections:
    unique: dict[str, str]
    defaults: dict[str, str]
    right_ids: dict[str, int]
    overrides: dict[tuple[str, str], list[tuple[str, array]]]

    @classmethod
    def load(cls, path: Path) -> Corrections:
        """Index exceptions by (left, form), packing right neighbors as UInt32."""
        unique = dict(pl.read_parquet(path / "unigrams.parquet").iter_rows())
        defaults = dict(pl.read_parquet(path / "defaults.parquet").iter_rows())
        pairs = pl.scan_parquet(path / "triplets.parquet")
        rights = pairs.select("right").unique().collect(engine="streaming")["right"]
        ids = {w: i for i, w in enumerate(rights)}
        overrides = defaultdict(list)
        if ids:
            encoded = pairs.with_columns(
                pl.col("right").cast(pl.Enum(rights)).to_physical(),
            )
            total = json.loads((path / "meta.json").read_text())["exceptions"]
            with tqdm(total=total, desc="Indexing exceptions", unit_scale=True) as bar:
                for batch in encoded.collect_batches(chunk_size=1_000_000):
                    groups = batch.group_by("left", "form", "correction").agg(
                        pl.col("right").sort(),
                    )
                    for left, form, word, group in groups.iter_rows(buffer_size=16):
                        overrides[left, form].append((word, array("I", group)))
                    bar.update(len(batch))
        return cls(unique, defaults, ids, overrides)

    def resolve(self, left: str | None, form: str, right: str | None) -> str:
        """Consult exceptions before falling back to the ambiguous form's default."""
        if left is not None and right in self.right_ids:
            key = self.right_ids[right]
            for word, group in self.overrides.get((left, form), ()):
                i = bisect_left(group, key)
                if i < len(group) and group[i] == key:
                    return word
        return self.defaults[form]

    def correct(self, text: str) -> str:
        """Edit token spans in a rolling window of uniquely corrected neighbors."""
        pieces = []
        cursor = 0
        left = form = original = None
        start = end = 0
        # A final gap flushes the last token. Only the unique correction enters
        # the next window, even if an exception changes what we write.
        for token in chain(edit_tokens(text), [None]):
            raw = right = None
            if token is not None and token.lastgroup == "word":
                raw = unicodedata.normalize("NFC", token.group()).lower()
                right = self.unique.get(raw, raw)
            if form is not None:
                word = form
                if form in self.defaults:
                    word = self.resolve(left, form, right)
                if word != original:
                    pieces.append(text[cursor:start])
                    pieces.append(_restore_case(text[start:end], word))
                    cursor = end
            left, form, original = form, right, raw
            if token is not None:
                start, end = token.span()
        return "".join([*pieces, text[cursor:]]) if pieces else text


def _restore_case(original: str, word: str) -> str:
    """Only substitute letters which gain a mark. Preserve case and separators."""
    chars = list(original)
    if len(chars) != len(word):
        chars = regex.findall(r"\X", original)
    if len(chars) != len(word):
        return original
    for i, char in enumerate(chars):
        if char.isascii() and not word[i].isascii():
            chars[i] = word[i].upper() if char.isupper() else word[i]
    return "".join(chars)


def _correct_file(
    model: Corrections, source: Path, destination: Path, docs: int,
) -> None:
    with tqdm(total=docs, desc=source.stem, unit="doc") as bar:

        def correct_batch(batch: pl.DataFrame) -> pl.DataFrame:
            texts = pl.Series(
                "text", (model.correct(t) for t in batch["text"]), pl.String,
            )
            bar.update(len(batch))
            return batch.with_columns(texts)

        scan = pl.scan_parquet(source)
        scan.map_batches(correct_batch, streamable=True).sink_parquet(
            destination, engine="streaming", maintain_order=True,
        )


def correct_splits(
    splits: Path, diacritics: Path, output_dir: Path, *, force: bool = False,
) -> CorrectedMeta:
    """Write corrected copies of all splits with the same document order and schema."""
    for source in (splits, diacritics):
        if source.resolve().is_relative_to(output_dir.resolve()):
            msg = "Corrected splits need a separate output directory"
            raise ValueError(msg)
    record = json.loads((splits / "meta.json").read_text())
    model_meta = (diacritics / "meta.json").read_bytes()
    fingerprint = hashlib.sha256(model_meta).hexdigest()
    key = {**record, "correction": f"v{versions.CORRECTIONS}-{fingerprint}"}

    def make(out: Path) -> CorrectedMeta:
        model = Corrections.load(diacritics)
        for split in SPLITS:
            name = f"{split}.parquet"
            _correct_file(model, splits / name, out / name, record["docs"][split])
        return CorrectedMeta(**key)

    return build(output_dir, key, make, lambda d: CorrectedMeta(**d), force=force)
