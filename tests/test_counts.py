import json
from dataclasses import asdict
from typing import TYPE_CHECKING

import polars as pl

from pldict.corpus import CorpusMeta
from pldict.dict.counts import make_counts

if TYPE_CHECKING:
    from pathlib import Path


def _write_splits(path: Path, splits: dict[str, list[tuple[str, str]]]) -> None:
    path.mkdir()
    for split, rows in splits.items():
        pl.DataFrame(
            [(f"id{i}", source, text) for i, (source, text) in enumerate(rows)],
            schema={"doc_id": pl.String, "source": pl.String, "text": pl.String},
            orient="row",
        ).write_parquet(path / f"{split}.parquet")
    corpora = [
        CorpusMeta(name, {"sha256": "1"}, 2, "HIGH", 0, 0, 0, 0, 0)
        for name in ("forum", "wiki")
    ]
    meta = {"split_version": 1, "train": 0.6, "test": 0.2, "seed": 0}
    meta["corpora"] = [asdict(c) for c in corpora]
    (path / "meta.json").write_text(json.dumps(meta))


def test_make_counts(tmp_path: Path) -> None:
    splits, out = tmp_path / "splits", tmp_path / "counts"
    _write_splits(
        splits,
        {
            "train": [("forum", "Ala ma kota. Ala"), ("wiki", "kot"), ("forum", "ma")],
            "test": [("forum", "Ala")],
            "validation": [],
        },
    )

    metas = make_counts(splits, out, max_workers=1, per_batch=1)

    assert {(m.split, m.dataset, m.docs) for m in metas} == {
        ("train", "forum", 2),
        ("train", "wiki", 1),
        ("test", "forum", 1),
        ("test", "wiki", 0),
        ("validation", "forum", 0),
        ("validation", "wiki", 0),
    }
    forum = out / "train" / "forum"
    assert pl.read_parquet(forum / "unigrams.parquet").sort("form").rows() == [
        ("Ala", 2, 2),
        ("kota", 1, 0),
        ("ma", 2, 1),
    ]
    assert pl.read_parquet(forum / "bigrams.parquet").sort("w1").rows() == [
        ("ala", "ma", 1),
        ("ma", "kota", 1),
    ]
    empty = pl.read_parquet(out / "validation" / "wiki" / "unigrams.parquet")
    assert empty.schema == {"form": pl.String, "n": pl.Int64, "n_initial": pl.Int64}

    written = (forum / "meta.json").stat().st_mtime_ns
    assert make_counts(splits, out, max_workers=1) == metas  # up to date: skipped
    assert (forum / "meta.json").stat().st_mtime_ns == written
