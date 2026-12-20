import json
from typing import TYPE_CHECKING

import polars as pl

from pldict.dict.combine import make_combined

if TYPE_CHECKING:
    from pathlib import Path


def test_make_combined_saves_what_the_wordlist_lists(tmp_path: Path) -> None:
    counts = tmp_path / "counts" / "forum"
    counts.mkdir(parents=True)
    pl.DataFrame(
        {"form": ["ala", "ma", "kota"], "n": [10, 10, 10], "n_initial": [10, 0, 0]},
    ).write_parquet(counts / "unigrams.parquet")
    pl.DataFrame(
        {"w1": ["ala", "ma"], "w2": ["ma", "kota"], "n": [10, 10]},
    ).write_parquet(counts / "bigrams.parquet")
    (counts / "meta.json").write_text(
        json.dumps({"dataset": "forum", "tokenizer_version": 3}),
    )
    out = tmp_path / "out" / "main_pl.combined"

    make_combined([counts], out, date=0)

    words = pl.read_parquet(out.with_suffix(".words.parquet"))
    nexts = pl.read_parquet(out.with_suffix(".nexts.parquet"))
    assert sorted(words["word"]) == ["ala", "kota", "ma"]
    assert nexts.select("w1", "w2", "n").sort("w1").rows() == [
        ("ala", "ma", 10),
        ("ma", "kota", 10),
    ]
    text = out.read_text()
    for word, f in words.select("word", "f").iter_rows():
        assert f" word={word},f={f}\n" in text
    for w2, f in nexts.select("w2", "f").iter_rows():
        assert f"  bigram={w2},f={f}\n" in text
    assert text.count("  bigram=") == len(nexts)
