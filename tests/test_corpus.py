import json
from compression import zstd
from typing import TYPE_CHECKING

import polars as pl
import pytest

from pldict import corpus

if TYPE_CHECKING:
    from pathlib import Path


def _write_dataset(path: Path, texts: list[tuple[str, str]], sha256: str) -> None:
    path.mkdir(exist_ok=True)
    with zstd.open(path / "data.jsonl.zst", "wt", encoding="utf-8") as f:
        for i, (quality, text) in enumerate(texts):
            meta = {"url": f"https://x.pl/{i}", "quality": quality}
            f.write(json.dumps({"text": text, "meta": meta}) + "\n")
    (path / "download.json").write_text(json.dumps({"sha256": sha256}))


def test_make_corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(corpus, "_BATCH_BYTES", 1)  # every document is its own job
    raw, out = tmp_path / "forum", tmp_path / "corpus" / "forum"
    copied = "Ta strona używa ciasteczek, a to zdanie ma ponad 60 znaków długości."
    texts = [
        ("HIGH", "<b>Cześć</b>  😂"),
        ("LOW", "spam"),
        ("HIGH", " "),
        ("HIGH", copied),
        ("HIGH", f"{copied} b"),
        ("HIGH", "Cześć 😂"),
    ]
    _write_dataset(raw, texts, sha256="1")

    meta = corpus.make_corpus(raw, out, max_workers=2)

    assert (meta.docs_read, meta.docs_before_dedup, meta.docs) == (6, 4, 3)
    assert meta.chars == len("Cześć 😂" + copied + "b")
    assert pl.read_parquet(out / "data.parquet").rows() == [
        ("https://x.pl/0", "forum", "Cześć 😂", 0),
        ("https://x.pl/3", "forum", copied, 0),
        ("https://x.pl/4", "forum", "b", pytest.approx(1 - 1 / len(f"{copied} b"))),
    ]
    assert sorted(p.name for p in out.iterdir()) == ["data.parquet", "meta.json"]


def test_rebuilds_only_when_the_input_changed(tmp_path: Path) -> None:
    raw, out = tmp_path / "forum", tmp_path / "corpus"
    _write_dataset(raw, [("HIGH", "a")], sha256="1")
    corpus.make_corpus(raw, out, max_workers=1)

    longer = [("HIGH", "a"), ("HIGH", "b")]
    _write_dataset(raw, longer, sha256="1")  # same sha256: skipped
    assert corpus.make_corpus(raw, out, max_workers=1).docs == 1
    _write_dataset(raw, longer, sha256="2")
    assert corpus.make_corpus(raw, out, max_workers=1).docs == len(longer)


def test_output_dir_can_be_a_symlink(tmp_path: Path) -> None:
    raw, real, link = tmp_path / "forum", tmp_path / "disk" / "forum", tmp_path / "x"
    _write_dataset(raw, [("HIGH", "a")], sha256="1")
    real.mkdir(parents=True)
    link.symlink_to(real)

    corpus.make_corpus(raw, link, max_workers=1)

    assert link.is_symlink()
    assert (real / "data.parquet").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["disk", "forum", "x"]
