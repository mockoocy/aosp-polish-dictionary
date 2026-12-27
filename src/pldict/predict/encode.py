"""Training examples in FUTO's keyboard format, from the splits.

After converting to FUTO format, texts are tokenized to prepare
for the training"""

import json
import multiprocessing
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import sentencepiece as spm
from tqdm import tqdm

from pldict import versions
from pldict.build import build
from pldict.futo import to_futo_input
from pldict.predict.futo import FUTO_IDS
from pldict.predict.keyboard import mixes, taps
from pldict.split import SPLITS

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

CONTEXT = 70  # characters before the word, as the app sends
LENGTH = 64  # tokens per example, we don't really need long context windows.
SEED = 0
# Text per worker task, in characters to avoid problems arising from
# documents being variable sized..
_CHARS = 2**24
_TAPS = 128  # taps mixed at once: x 256 points, small enough for the CPU cache
_WORD = re.compile(r"(?i)\b[a-ząćęłńóśźż]+(?:['-][a-ząćęłńóśźż]+)*\b")
_SPECIAL = list(FUTO_IDS.values())  # tokens a context must not contain


@dataclass(frozen=True, slots=True)
class EncodedMeta:
    """meta.json of an encoded splits directory."""

    encoded_version: int
    examples: dict  # CONTEXT, LENGTH, SEED
    tokenizer: dict  # tokenizers/<name>/meta.json
    splits: dict  # splits/meta.json
    count: dict[str, int]  # examples per split
    dropped: dict[str, int]  # special tokens in the context, or too long to fit


def targets(text: str, rng: np.random.Generator) -> list[tuple[str, str, str]]:
    """(context, typed, word) every CONTEXT characters of text."""
    rows, last = [], -1
    for step in range(0, len(text), CONTEXT):
        word = _WORD.search(text, step)
        if word is None:
            break
        if word.start() != last:
            last = word.start()
            context = text[max(0, last - CONTEXT) : last]
            typed = word[0][: int(rng.integers(len(word[0]) + 1))]
            rows.append((context, typed, word[0]))
    return rows


def encode(
    sp: spm.SentencePieceProcessor,
    rows: list[tuple[str, str, str]],
    rng: np.random.Generator,
    *,
    threads: int,
) -> tuple[pl.DataFrame, int]:
    """The examples' ids, keys and weights, and how many were dropped."""
    schema = {"context": pl.String, "typed": pl.String, "word": pl.String}
    texts = pl.DataFrame(rows, schema=schema, orient="row").select(
        head=to_futo_input(pl.col("context"), pl.lit("")),
        tail=pl.when(pl.col("typed") != "")
        .then(to_futo_input(pl.lit(""), pl.col("typed")) + pl.col("word") + " <XEC>")
        .otherwise(pl.col("word") + " "),
        letters=pl.col("typed").str.replace_all("[^a-zA-Z]", "").str.to_lowercase(),
    )
    letters = texts["letters"].to_list()
    points = np.concatenate([np.zeros((0, 2)), *(taps(w, rng) for w in letters)])
    mixed = [mixes(points[i : i + _TAPS]) for i in range(0, len(points) or 1, _TAPS)]
    keys = np.concatenate([k for k, _ in mixed]).astype(np.uint8)
    weights = np.round(np.concatenate([w for _, w in mixed]) * 255).astype(np.uint8)
    per_word = 4 * np.array([len(w) for w in letters], np.int64)  # 4 per tap

    examples = pl.DataFrame(
        {
            "head": _token_lists(sp, texts["head"], add_bos=True, num_threads=threads),
            "tail": _token_lists(sp, texts["tail"], num_threads=threads),
            "keys": _lists(keys.ravel(), per_word),
            "weights": _lists(weights.ravel(), per_word),
        },
    )
    bos, context = pl.col("head").list.head(1), pl.col("head").list.slice(1)
    # context tokens that fit after BOS; cast, as list lengths are unsigned
    fits = LENGTH - 1 - pl.col("tail").list.len().cast(pl.Int64)
    special = context.list.eval(pl.element().is_in(_SPECIAL)).list.any()
    frame = examples.filter(fits >= 0, ~special).select(
        ids=pl.concat_list(bos, context.list.tail(fits), "tail"),
        keys="keys",
        weights="weights",
    )
    return frame, len(rows) - len(frame)


def _token_lists(
    sp: spm.SentencePieceProcessor,
    texts: pl.Series,
    **options: object,
) -> pl.Series:
    """Token ids of each text, as a column of lists."""
    ids = sp.encode(texts.to_list(), return_type="numpy", **options)
    lengths = np.fromiter(map(len, ids), np.int64, len(ids))
    return _lists(
        np.concatenate([np.zeros(0, np.uint16), *ids]).astype(np.uint16),
        lengths,
    )


def _lists(values: np.ndarray, lengths: np.ndarray) -> pl.Series:
    """Split values into consecutive lists of the given lengths.

    Much faster than a Series of many small arrays, which polars converts one by one.
    Example:
    values  = [1, 0, 3, 4]   # every row's items, back to back
    lengths = [0, 3, 0, 1]   # how many items each row gets
    # wanted:  [], [1, 0, 3], [], [4]
    """
    width = int(lengths.max(initial=1))
    padded = np.zeros((len(lengths), width), values.dtype)
    padded[np.arange(width) < lengths[:, None]] = values
    return pl.select(
        pl.lit(pl.Series(padded)).arr.to_list().list.head(pl.lit(pl.Series(lengths))),
    ).to_series()


def chunks(texts: Iterable[str], chars: int) -> Iterator[list[str]]:
    """Consecutive texts, grouped until each group has at least `chars` characters."""
    chunk, size = [], 0
    for text in texts:
        chunk.append(text)
        size += len(text)
        if size >= chars:
            yield chunk
            chunk, size = [], 0
    if chunk:
        yield chunk


@dataclass(frozen=True, slots=True)
class _Part:
    """One worker task results."""

    model: Path
    texts: list[str]
    seed: tuple[int, ...]
    out: Path


def _encode_part(part: _Part) -> tuple[int, int, int]:
    """Write the part's examples; return documents, examples and dropped examples."""
    sp = spm.SentencePieceProcessor(model_file=str(part.model))
    rng = np.random.default_rng(part.seed)
    rows = [r for text in part.texts for r in targets(text, rng)]
    frame, dropped = encode(sp, rows, rng, threads=1)
    frame.write_parquet(part.out)
    return len(part.texts), len(frame), dropped


def make_encoded(
    splits_dir: Path,
    tokenizer_dir: Path,
    output_dir: Path,
    *,
    max_workers: int,
    force: bool = False,
) -> EncodedMeta:
    """Write training examples of every split to output_dir/<split>.parquet.

    Args:
        splits_dir: Written by make_splits.
        tokenizer_dir: Written by train_tokenizer.
        output_dir: Replaced if outdated.
        max_workers: Parallel processes, each needing ~1.1 GiB (see _CHARS).
        force: Rebuild even if up to date.

    Returns:
        The record written to meta.json.
    """
    tokenizer = json.loads((tokenizer_dir / "meta.json").read_text())
    splits = json.loads((splits_dir / "meta.json").read_text())
    examples = {"context": CONTEXT, "length": LENGTH, "seed": SEED}

    def make(out: Path) -> EncodedMeta:
        model = tokenizer_dir / "tokenizer.model"
        count = dict.fromkeys(SPLITS, 0)
        dropped = dict.fromkeys(SPLITS, 0)
        context = multiprocessing.get_context("forkserver")
        with ProcessPoolExecutor(max_workers, context, max_tasks_per_child=1) as pool:
            for i, name in enumerate(SPLITS):
                (out / name).mkdir()
                scan = pl.scan_parquet(splits_dir / f"{name}.parquet").select("text")
                texts = (t for batch in scan.collect_batches() for t in batch["text"])
                parts = (
                    _Part(model, chunk, (SEED, i, p), out / name / f"{p:05}.parquet")
                    for p, chunk in enumerate(chunks(texts, _CHARS))
                )
                done = pool.map(_encode_part, parts, buffersize=2 * max_workers)
                with tqdm(total=splits["docs"][name], unit="doc", desc=name) as bar:
                    for docs, n, lost in done:
                        count[name] += n
                        dropped[name] += lost
                        bar.update(docs)
                pl.scan_parquet(out / name).sink_parquet(out / f"{name}.parquet")
                shutil.rmtree(out / name)
        return EncodedMeta(
            versions.ENCODED,
            examples,
            tokenizer,
            splits,
            count,
            dropped,
        )

    key = {
        "encoded_version": versions.ENCODED,
        "examples": examples,
        "tokenizer": tokenizer,
        "splits": splits,
    }
    return build(output_dir, key, make, lambda r: EncodedMeta(**r), force=force)
