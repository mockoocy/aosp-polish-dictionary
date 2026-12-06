"""I/O logic related to making the uni/bigram counts."""

import itertools
import json
import shutil
import sys
import tempfile
from compression import zstd
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import duckdb

from pldict import tokenizer
from pldict.counts import (
    BIGRAMS,
    UNIGRAMS,
    DataError,
    Meta,
    bigram_rows,
    count_texts,
    doc_text,
    unigram_rows,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from datetime import datetime

    from pldict.counts import CountSettings


class Progress(Protocol):
    """Wraps an iterable to report progress, like `tqdm(items, desc, total)`."""

    def __call__[T](self, items: Iterable[T], desc: str, total: int) -> Iterable[T]: ...


@dataclass(frozen=True, slots=True)
class Runtime:
    """The machine make_counts runs on. Built in cli.py; tests pass in-process fakes."""

    pmap: Callable[..., Iterable[object]]  # stands for parallel map :)
    connect: Callable[[Path], duckdb.DuckDBPyConnection]
    now: Callable[[], datetime]
    progress: Progress
    workers: int


def _measure_zst_size(src: Path) -> int:
    """Measure the decompressed size of src.

    Takes one decompress pass: zstd files compressed as a stream don't record it.

    Args:
        src: A .zst file.

    Returns:
        Decompressed size in bytes.
    """
    total = 0
    with zstd.open(src, "rb") as f:
        while chunk := f.read(1 << 24):
            total += len(chunk)
    return total


def split(src: Path, parts: Path, part_bytes: int) -> Iterator[Path]:
    """Cut src into part files of about part_bytes each, decompressed.

    Args:
        src: .jsonl.zst with one JSON document per line.
        parts: Output directory.
        part_bytes: Target decompressed size of one part.

    Yields:
        The part files, in order.
    """
    parts.mkdir()
    with zstd.open(src, "rb") as f:
        lines = (line for line in f if line.strip())
        for i in itertools.count():
            path = parts / f"{i:05d}.jsonl.zst"
            size = 0
            with zstd.open(path, "wb", level=1) as out:
                for line in lines:
                    out.write(line if line.endswith(b"\n") else line + b"\n")
                    size += len(line)
                    if size >= part_bytes:
                        break
            if not size:
                path.unlink()
                return
            yield path


def _write_tsv(path: Path, lines: Iterable[str]) -> None:
    with zstd.open(path, "wt", encoding="utf-8", level=1) as f:
        f.writelines(lines)


def count_part(part: Path, shards: Path) -> tuple[int, int]:
    """Count one part file into shards/<part>.{unigrams,bigrams}.tsv.zst.

    Args:
        part: Part file from `split`.
        shards: Directory of all shards.

    Returns:
        Documents and tokens in the part.

    Raises:
        DataError: A line is not a JSON object with a string "text".
    """
    with zstd.open(part, "rb") as f:
        c = count_texts(doc_text(line, f"{part}:{i}") for i, line in enumerate(f, 1))
    name = part.name.removesuffix(".jsonl.zst")
    _write_tsv(shards / f"{name}.unigrams.tsv.zst", unigram_rows(c))
    _write_tsv(shards / f"{name}.bigrams.tsv.zst", bigram_rows(c))
    return c.docs, c.unigrams.total()


_WRITE_UNIGRAMS = """
COPY (
    SELECT
        form,
        SUM(n)::BIGINT AS n,
        SUM(n_initial)::BIGINT AS n_initial
    FROM read_csv(
        $src,
        delim = '\t',
        header = FALSE,
        auto_detect = FALSE,
        quote = '',
        escape = '',
        columns = $cols
    )
    GROUP BY form
    HAVING SUM(n) >= $min_count
    ORDER BY n DESC, form
) TO $out (FORMAT PARQUET);
"""

_WRITE_BIGRAMS = """
COPY (
    SELECT
        w1,
        w2,
        SUM(n)::BIGINT AS n
    FROM read_csv(
        $src,
        delim = '\t',
        header = FALSE,
        auto_detect = FALSE,
        quote = '',
        escape = '',
        columns = $cols
    )
    GROUP BY w1, w2
    HAVING SUM(n) >= $min_count
    ORDER BY n DESC, w1, w2
) TO $out (FORMAT PARQUET);
"""


def reduce(
    con: duckdb.DuckDBPyConnection,
    shards: Path,
    out: Path,
    min_count: int,
) -> tuple[int, int]:
    """Sum all shards, drop entries below min_count, write sorted parquet files.

    Args:
        con: DuckDB connection; its memory limit and spill directory apply.
        shards: Directory of shard files from `count_part`.
        out: Directory for unigrams.parquet and bigrams.parquet.
        min_count: Pruning threshold, applied after the full sum.

    Returns:
        Rows written to unigrams.parquet and bigrams.parquet.
    """
    (uni,) = con.execute(
        _WRITE_UNIGRAMS,
        {
            "src": str(shards / "*.unigrams.tsv.zst"),
            "cols": UNIGRAMS,
            "min_count": min_count,
            "out": str(out / "unigrams.parquet"),
        },
    ).fetchone()
    (bi,) = con.execute(
        _WRITE_BIGRAMS,
        {
            "src": str(shards / "*.bigrams.tsv.zst"),
            "cols": BIGRAMS,
            "min_count": min_count,
            "out": str(out / "bigrams.parquet"),
        },
    ).fetchone()
    return uni, bi


@dataclass(frozen=True, slots=True)
class Plan:
    """How a dataset is cut: one part per worker."""

    part_bytes: int  # decompressed size of one part
    parts: int


@dataclass(frozen=True, slots=True)
class Totals:
    """What counting produced."""

    docs: int
    tokens: int  # before pruning
    unigrams: int  # rows in unigrams.parquet
    bigrams: int  # rows in bigrams.parquet


def analyze(src: Path, workers: int) -> Plan:
    """Check the inputs and plan the split into one part per worker.

    Args:
        src: The dataset's .jsonl.zst; its download.json must sit next to it.
        workers: Number of parallel workers.

    Returns:
        Part size and number of parts.

    Raises:
        DataError: src or download.json is missing, or src is empty.
    """
    for path in (src, src.parent / "download.json"):
        if not path.is_file():
            msg = f"missing input: {path}"
            raise DataError(msg)
    total = _measure_zst_size(src)
    if not total:
        msg = f"no data in {src}"
        raise DataError(msg)
    part_bytes = -(-total // workers)
    return Plan(part_bytes=part_bytes, parts=-(-total // part_bytes))


def _count(src: Path, out: Path, plan: Plan, min_count: int, rt: Runtime) -> Totals:
    """Split src, count the parts in parallel, sum them into out/*.parquet"""
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        parts, shards = Path(tmp) / "parts", Path(tmp) / "shards"
        shards.mkdir()
        jobs = rt.pmap(
            count_part,
            rt.progress(split(src, parts, plan.part_bytes), "split", plan.parts),
            itertools.repeat(shards),
        )
        results = rt.progress(jobs, "count", plan.parts)
        docs, tokens = map(sum, zip(*results, strict=True))
        with rt.connect(Path(tmp) / "spill") as con:
            uni, bi = reduce(con, shards, out, min_count)
    return Totals(docs=docs, tokens=tokens, unigrams=uni, bigrams=bi)


def _write_meta(
    src: Path,
    out: Path,
    settings: CountSettings,
    totals: Totals,
    now: datetime,
) -> Meta:
    """Write out/meta.json."""
    meta = Meta(
        dataset=out.name,
        source=str(src),
        download=json.loads((src.parent / "download.json").read_text()),
        tokenizer_version=tokenizer.VERSION,
        settings=settings,
        docs=totals.docs,
        tokens=totals.tokens,
        unigrams=totals.unigrams,
        bigrams=totals.bigrams,
        tools={
            "python": sys.version.split()[0],
            "duckdb": duckdb.__version__,
            "pldict": version("pldict"),
        },
        created=now.isoformat(timespec="seconds"),
    )
    (out / "meta.json").write_text(meta.to_json())
    return meta


def make_counts(
    src: Path,
    out: Path,
    settings: CountSettings,
    rt: Runtime,
    *,
    force: bool = False,
) -> Meta:
    """Count one dataset into out/{unigrams.parquet, bigrams.parquet, meta.json}.

    Args:
        src: The dataset's .jsonl.zst.
        out: Counts directory of this dataset.
        settings: Counting settings.
        rt: Parallelism, DuckDB, clock, progress.
        force: Recount even if up-to-date counts exist.

    Returns:
        The meta.json record.

    Raises:
        DataError: An input is missing, empty or malformed.
    """
    if not force and (out / "meta.json").exists():
        meta = Meta.from_json((out / "meta.json").read_text())
        if (meta.tokenizer_version, meta.settings) == (tokenizer.VERSION, settings):
            return meta
    plan = analyze(src, rt.workers)
    totals = _count(src, out, plan, settings.min_count, rt)
    return _write_meta(src, out, settings, totals, rt.now())
