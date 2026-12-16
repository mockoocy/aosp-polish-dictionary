"""Turning raw datasets into clean parquet files that later steps share."""

import itertools
import json
import shutil
from compression import zstd
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from typing import TYPE_CHECKING

import polars as pl
from tqdm import tqdm

from pldict import versions
from pldict.clean import clean

if TYPE_CHECKING:
    from pathlib import Path

QUALITY = "HIGH"  # SpeakLeash label; other documents are dropped

_SCHEMA = {"doc_id": pl.String, "source": pl.String, "text": pl.String}
_BATCH_BYTES = 16 << 20  # raw JSON per worker job
_ROW_GROUP = 10_000  # documents; later steps can read row groups in parallel


@dataclass(frozen=True, slots=True)
class CorpusMeta:
    """meta.json of one corpus directory."""

    dataset: str
    download: dict[str, str]  # download.json of the raw dataset
    corpus_version: int
    quality: str
    docs_read: int
    docs: int  # rows in data.parquet
    chars: int


def _clean_batch(source: str, lines: list[bytes], out: Path) -> tuple[int, int, int]:
    """Filter and clean raw JSON lines into one part file.

    Returns:
        Documents read, documents kept, characters kept.
    """
    rows = []
    for line in lines:
        document = json.loads(line)
        meta = document["meta"]
        if meta.get("quality") == QUALITY and (text := clean(document["text"])):
            rows.append((meta.get("url") or meta["name"], source, text))
    pl.DataFrame(rows, schema=_SCHEMA, orient="row").write_parquet(out)
    return len(lines), len(rows), sum(len(text) for *_, text in rows)


def make_corpus(
    source_dir: Path,
    output_dir: Path,
    *,
    max_workers: int = 6,
    force: bool = False,
) -> CorpusMeta:
    """Clean one dataset into output_dir/{data.parquet, meta.json}.

    Files go to <output_dir>.part first; output_dir appears only when complete.

    Args:
        source_dir: Directory with data.jsonl.zst and download.json.
        output_dir: Corpus directory of this dataset. Replaced if outdated.
        max_workers: Max parallel workers.
        force: Rebuild even if up to date.

    Returns:
        The record written to meta.json.
    """
    download = json.loads((source_dir / "download.json").read_text())
    metafile = output_dir / "meta.json"
    if not force and metafile.exists():
        meta = CorpusMeta(**json.loads(metafile.read_text()))
        built_from = (meta.download["sha256"], meta.corpus_version, meta.quality)
        if built_from == (download["sha256"], versions.CORPUS, QUALITY):
            return meta

    tmp = output_dir.with_name(output_dir.name + ".part")
    parts = tmp / "parts"
    shutil.rmtree(tmp, ignore_errors=True)
    parts.mkdir(parents=True)

    docs_read = docs = chars = 0
    with (
        zstd.open(source_dir / "data.jsonl.zst") as stream,
        ProcessPoolExecutor(max_workers) as pool,
        tqdm(unit="doc", desc=source_dir.name) as bar,
    ):
        for n_read, n_docs, n_chars in pool.map(
            partial(_clean_batch, source_dir.name),
            iter(lambda: stream.readlines(_BATCH_BYTES), []),
            (parts / f"{i:06}.parquet" for i in itertools.count()),
            buffersize=2 * max_workers,
        ):
            docs_read += n_read
            docs += n_docs
            chars += n_chars
            bar.update(n_read)

    pl.scan_parquet(parts / "*.parquet").sink_parquet(
        tmp / "data.parquet",
        row_group_size=_ROW_GROUP,
    )
    shutil.rmtree(parts)

    meta = CorpusMeta(
        dataset=source_dir.name,
        download=download,
        corpus_version=versions.CORPUS,
        quality=QUALITY,
        docs_read=docs_read,
        docs=docs,
        chars=chars,
    )
    (tmp / "meta.json").write_text(
        json.dumps(asdict(meta), indent=2, ensure_ascii=False) + "\n",
    )
    shutil.rmtree(output_dir, ignore_errors=True)
    tmp.rename(output_dir)
    return meta
