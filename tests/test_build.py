from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

from pldict.build import build

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class _Meta:
    version: int
    lines: int


def _build(out: Path, version: int, text: str, *, force: bool = False) -> _Meta:
    def make(tmp: Path) -> _Meta:
        (tmp / "data.txt").write_text(text)
        return _Meta(version=version, lines=text.count("\n"))

    return build(out, {"version": version}, make, lambda d: _Meta(**d), force=force)


def test_builds_only_when_the_key_changes(tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert _build(out, 1, "a\n") == _Meta(1, 1)
    assert _build(out, 1, "a\nb\n") == _Meta(1, 1)  # same key: skipped
    assert (out / "data.txt").read_text() == "a\n"
    assert _build(out, 1, "a\nb\n", force=True) == _Meta(1, 2)
    assert _build(out, 2, "c\n") == _Meta(2, 1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out"]


def test_failed_build_keeps_the_old_output(tmp_path: Path) -> None:
    out = tmp_path / "out"
    _build(out, 1, "a\n")

    def fail(tmp: Path) -> _Meta:
        (tmp / "data.txt").write_text("half")
        raise RuntimeError

    with pytest.raises(RuntimeError):
        build(out, {"version": 2}, fail, lambda d: _Meta(**d))
    assert (out / "data.txt").read_text() == "a\n"
    assert _build(out, 1, "x") == _Meta(1, 1)  # still up to date


def test_output_can_be_a_symlink(tmp_path: Path) -> None:
    real, link = tmp_path / "disk" / "out", tmp_path / "out"
    real.mkdir(parents=True)
    link.symlink_to(real)

    _build(link, 1, "a\n")

    assert link.is_symlink()
    assert (real / "data.txt").read_text() == "a\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["disk", "out"]
