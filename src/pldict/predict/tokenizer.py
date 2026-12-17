"""SentencePiece tokenizer for the keyboard model for FUTO Keyboard."""

import io
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import polars as pl
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as sp_model

from pldict import versions
from pldict.build import build
from pldict.predict.futo import FUTO_SYMBOLS

if TYPE_CHECKING:
    from pathlib import Path

POLISH_LETTERS = "aąbcćdeęfghijklłmnńoóprsśtuwyzźż"

OPTIONS = {
    "model_type": "unigram",
    "treat_whitespace_as_suffix": True,  # "do " -> "do▁": a trailing space ends a word
    "add_dummy_prefix": False,
    "remove_extra_whitespaces": False,
    "split_digits": True,
    "byte_fallback": True,
    "normalization_rule_name": "nmt_nfkc",
    "pad_id": 0,
    "bos_id": 1,
    "eos_id": 2,
    "unk_id": 3,
    "user_defined_symbols": list(FUTO_SYMBOLS),  # ids 4-303, as in FUTO's model
    "required_chars": POLISH_LETTERS + POLISH_LETTERS.upper(),
    "input_format": "tsv",  # "word<TAB>count" lines, from word_counts
    "input_sentence_size": 0,  # use every word given
}

_WORD = re.compile(r"\w+")


@dataclass(frozen=True, slots=True)
class TokenizerSettings:
    """What a tokenizer is trained with."""

    vocab_size: int
    min_count: int  # words seen fewer times in train are left out


@dataclass(frozen=True, slots=True)
class TokenizerMeta:
    """meta.json of a tokenizer directory."""

    tokenizer_version: int
    settings: TokenizerSettings
    splits: dict  # splits/meta.json
    words: int  # distinct words trained on
    word_coverage: float  # their share of all word occurrences in train
    metrics: dict[str, dict[str, float]]


def word_counts(texts: pl.LazyFrame) -> pl.LazyFrame:
    """Count the words of a text column the way SentencePiece cuts lines."""
    return (
        texts.select(line=pl.col("text").str.split("\n"))
        .explode("line")
        .select(word=pl.col("line").str.extract_all(r"[^ ]+ ?"))
        .explode("word")
        .drop_nulls()
        .group_by("word")
        .agg(n=pl.len())
    )


def write_words(counts: pl.DataFrame, path: Path) -> None:
    """Write word counts as SentencePiece's "word<TAB>count" input, in a fixed order."""
    counts.sort(["n", "word"], descending=[True, False]).write_csv(
        path,
        separator="\t",
        include_header=False,
        quote_style="never",
    )


def train(
    words: Path,
    out: Path,
    *,
    vocab_size: int,
    threads: int,
) -> spm.SentencePieceProcessor:
    """Train on a write_words file into out/tokenizer.model."""
    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        input=str(words),
        model_writer=model,
        vocab_size=vocab_size,
        num_threads=threads,
        **OPTIONS,
    )
    proto = sp_model.ModelProto()
    proto.ParseFromString(model.getvalue())
    proto.trainer_spec.ClearField("input")
    proto.trainer_spec.ClearField("num_threads")
    (out / "tokenizer.model").write_bytes(proto.SerializeToString())
    return spm.SentencePieceProcessor(model_proto=proto.SerializeToString())


def evaluate(
    sp: spm.SentencePieceProcessor,
    validation: Path,
    *,
    threads: int = 1,
) -> dict[str, dict[str, float]]:
    """Measure the tokenizer on the validation split, in batches."""
    byte_ids = {i for i in range(sp.get_piece_size()) if sp.is_byte(i)}
    totals: defaultdict[str, Counter[str]] = defaultdict(Counter)
    batches = pl.scan_parquet(validation).select("source", "text")
    for batch in batches.collect_batches(chunk_size=10_000):
        texts = batch["text"].to_list()
        encoded = sp.encode(texts, num_threads=threads)
        for source, text, ids in zip(batch["source"], texts, encoded, strict=True):
            normalized = sp.normalize(text).replace("▁", " ")
            for key in (source, "all"):
                totals[key].update(
                    docs=1,
                    tokens=len(ids),
                    words=len(_WORD.findall(text)),
                    bytes=sum(i in byte_ids for i in ids),
                    normalized=normalized != text,
                    round_trip_failures=sp.decode(ids) != normalized,
                )
    return {
        key: {
            "docs": t["docs"],
            "tokens_per_word": round(t["tokens"] / max(t["words"], 1), 4),
            "byte_share": round(t["bytes"] / max(t["tokens"], 1), 6),
            "normalized_share": round(t["normalized"] / t["docs"], 4),
            "round_trip_failures": t["round_trip_failures"],
        }
        for key, t in sorted(totals.items())
    }


def make_tokenizer(
    splits_dir: Path,
    output_dir: Path,
    settings: TokenizerSettings,
    *,
    threads: int,
    force: bool = False,
) -> TokenizerMeta:
    """Train on the word counts of splits/train.parquet; measure on validation.

    Args:
        splits_dir: Written by make_splits.
        output_dir: Tokenizer directory. Replaced if outdated.
        settings: What to train with.
        threads: For SentencePiece.
        force: Rebuild even if up to date.

    Returns:
        The record written to meta.json.
    """
    splits = json.loads((splits_dir / "meta.json").read_text())

    def make(out: Path) -> TokenizerMeta:
        counts = word_counts(pl.scan_parquet(splits_dir / "train.parquet"))
        counts = counts.collect(engine="streaming")
        kept = counts.filter(pl.col("n") >= settings.min_count)
        words = out / "words.tsv"
        write_words(kept, words)
        sp = train(words, out, vocab_size=settings.vocab_size, threads=threads)
        words.unlink()
        return TokenizerMeta(
            tokenizer_version=versions.TOKENIZER,
            settings=settings,
            splits=splits,
            words=len(kept),
            word_coverage=round(kept["n"].sum() / counts["n"].sum(), 6),
            metrics=evaluate(sp, splits_dir / "validation.parquet", threads=threads),
        )

    key = {
        "tokenizer_version": versions.TOKENIZER,
        "settings": asdict(settings),
        "splits": splits,
    }
    return build(output_dir, key, make, _read_meta, force=force)


def _read_meta(record: dict) -> TokenizerMeta:
    settings = TokenizerSettings(**record["settings"])
    return TokenizerMeta(**{**record, "settings": settings})
