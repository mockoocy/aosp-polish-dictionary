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

from pldict import dedup, versions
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
    docs_before_dedup: int  # of the wanted quality
    chars_before_dedup: int
    docs: int  # rows in data.parquet
    chars: int


def _clean_batch(
    source: str,
    lines: list[bytes],
    out: Path,
) -> tuple[Path, int, int, int]:
    """Filter and clean raw JSON lines into one part file.

    Returns:
        The part file, documents read, documents kept, characters kept.
    """
    rows = []
    for line in lines:
        document = json.loads(line)
        meta = document["meta"]
        if meta.get("quality") == QUALITY and (text := clean(document["text"])):
            rows.append((meta.get("url") or meta["name"], source, text))
    pl.DataFrame(rows, schema=_SCHEMA, orient="row").write_parquet(out)
    return out, len(lines), len(rows), sum(len(text) for *_, text in rows)


def make_corpus(
    source_dir: Path,
    output_dir: Path,
    *,
    max_workers: int = 6,
    force: bool = False,
) -> CorpusMeta:
    """Clean and deduplicate one dataset into output_dir/{data.parquet, meta.json}.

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
        old = json.loads(metafile.read_text())
        built_from = (old["download"]["sha256"], old["corpus_version"], old["quality"])
        if built_from == (download["sha256"], versions.CORPUS, QUALITY):
            return CorpusMeta(**old)

    output_dir = output_dir.resolve()  # a symlink: replace its target, keep it
    tmp = output_dir.with_name(output_dir.name + ".part")
    cleaned, deduped = tmp / "cleaned", tmp / "deduped"
    shutil.rmtree(tmp, ignore_errors=True)
    cleaned.mkdir(parents=True)
    deduped.mkdir()

    with (
        zstd.open(source_dir / "data.jsonl.zst") as stream,
        ProcessPoolExecutor(max_workers) as pool,
        tqdm(unit="doc", desc=f"{source_dir.name}: clean") as bar,
    ):
        parts = []
        for part in pool.map(
            partial(_clean_batch, source_dir.name),
            iter(lambda: stream.readlines(_BATCH_BYTES), []),
            (cleaned / f"{i:06}.parquet" for i in itertools.count()),
            buffersize=2 * max_workers,
        ):
            parts.append(part)
            bar.update(part[1])
    paths, docs_read, docs, chars = zip(*parts, strict=True)
    docs_left, chars_left = dedup.dedupe_parts(
        paths,
        deduped,
        desc=f"{source_dir.name}: dedupe",
    )

    pl.scan_parquet(deduped / "*.parquet").sink_parquet(
        tmp / "data.parquet",
        row_group_size=_ROW_GROUP,
    )
    shutil.rmtree(cleaned)
    shutil.rmtree(deduped)

    meta = CorpusMeta(
        dataset=source_dir.name,
        download=download,
        corpus_version=versions.CORPUS,
        quality=QUALITY,
        docs_read=sum(docs_read),
        docs_before_dedup=sum(docs),
        chars_before_dedup=sum(chars),
        docs=docs_left,
        chars=chars_left,
    )
    (tmp / "meta.json").write_text(
        json.dumps(asdict(meta), indent=2, ensure_ascii=False) + "\n",
    )
    shutil.rmtree(output_dir, ignore_errors=True)
    tmp.rename(output_dir)
    return meta
