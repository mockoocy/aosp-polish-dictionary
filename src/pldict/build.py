"""Common logic related to writing output dirs for the tasks."""

import json
import shutil
from dataclasses import asdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def build[M](
    out: Path,
    key: dict[str, object],
    make: Callable[[Path], M],
    read: Callable[[dict], M],
    *,
    force: bool = False,
) -> M:
    """Make `out` unless its meta.json shows it was built from the same key.

    `make` writes into a fresh <out>.part directory, which replaces `out` only
    once complete, so an interrupted build never leaves a half-written output.

    Args:
        out: Output directory. A symlink keeps pointing to the new output.
        key: Everything the output depends on: input records, settings, step
            version. Stored in meta.json under the same names.
        make: Writes the output files into the directory it gets; returns the
            dataclass written to meta.json, which must contain the key.
        read: Turns an existing meta.json back into that dataclass.
        force: Rebuild even if up to date.

    Returns:
        The meta.json record of the output.
    """
    out = out.resolve()  # a symlink: replace its target, keep it
    metafile = out / "meta.json"
    if not force and metafile.exists():
        old = json.loads(metafile.read_text())
        if {k: old.get(k) for k in key} == key:
            return read(old)

    tmp = out.with_name(out.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    meta = make(tmp)
    record = asdict(meta)  # type: ignore[call-overload]
    assert key.items() <= record.items(), "the record must contain the key"
    (tmp / "meta.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n",
    )
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return meta
