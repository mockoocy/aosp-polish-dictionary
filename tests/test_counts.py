import json
from collections import Counter
from compression import zstd
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import duckdb
import pytest

from pldict.counts import CountSettings, DataError, count_texts
from pldict.ops import Runtime, make_counts

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

DOCS = [
    "Ala ma kota. Kot ma Alę.",
    "ala ma kota i psa",
    "Ala ma kota 😂 ma",
    "",
    "Kot ma Alę. Ala ma kota.",
]
FILES = ("unigrams.parquet", "bigrams.parquet", "meta.json")


def test_count_texts() -> None:
    c = count_texts(["Ala ma kota. Kot ma Alę.", "ala ma"])
    assert c.unigrams == Counter(
        {"ma": 3, "Ala": 1, "kota": 1, "Kot": 1, "Alę": 1, "ala": 1},
    )
    assert c.n_initial == Counter({"Ala": 1, "Kot": 1, "ala": 1})
    assert c.bigrams == Counter(
        {("ala", "ma"): 2, ("ma", "kota"): 1, ("kot", "ma"): 1, ("ma", "alę"): 1},
    )


def _dataset(root: Path, lines: list[str]) -> Path:
    src = root / "data" / "fake" / "data.jsonl.zst"
    src.parent.mkdir(parents=True)
    src.write_bytes(zstd.compress("".join(line + "\n" for line in lines).encode()))
    download = {"url": "fake", "sha256": "fake", "fetched_at": "2026-01-01"}
    (src.parent / "download.json").write_text(json.dumps(download))
    return src


def _runtime(
    workers: int,
    pmap: Callable[..., Iterable[object]] = map,
) -> Runtime:
    return Runtime(
        pmap=pmap,
        connect=lambda _spill: duckdb.connect(),
        now=lambda: datetime(2026, 1, 1, tzinfo=UTC),
        progress=lambda items, desc, total: items,  # noqa: ARG005
        workers=workers,
    )


def _rows(path: Path) -> list[tuple[object, ...]]:
    return sorted(duckdb.read_parquet(str(path)).fetchall())


def test_make_counts_equals_counting_all_at_once(tmp_path: Path) -> None:
    src = _dataset(tmp_path, [json.dumps({"text": d}) for d in DOCS])
    out = tmp_path / "counts" / "fake"
    settings = CountSettings()
    with ProcessPoolExecutor(2) as pool:
        meta = make_counts(src, out, settings, _runtime(3, pool.map))

    ref = count_texts(DOCS)
    keep = settings.min_count
    assert _rows(out / "unigrams.parquet") == sorted(
        (f, n, ref.n_initial[f]) for f, n in ref.unigrams.items() if n >= keep
    )
    assert _rows(out / "bigrams.parquet") == sorted(
        (a, b, n) for (a, b), n in ref.bigrams.items() if n >= keep
    )
    assert (meta.docs, meta.tokens) == (len(DOCS), ref.unigrams.total())
    assert list(out.parent.iterdir()) == [out]  # temp files are gone


def test_make_counts_rejects_line_without_text(tmp_path: Path) -> None:
    src = _dataset(tmp_path, ['{"text": "ok"}', '{"title": "no text"}'])
    with pytest.raises(DataError, match="'text'"):
        make_counts(src, tmp_path / "counts" / "fake", CountSettings(), _runtime(1))
