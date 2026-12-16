# pldict

Builds a Polish dictionary for AOSP-based keyboards (FUTO Keyboard, HeliBoard) from real word and bigram counts, weighted towards how people actually type.

## Getting data

`scripts/fetch_speekleash.py` downloads one [SpeakLeash](https://speakleash.org) dataset into `downloads/<dataset>/` (`data.jsonl.zst`, `manifest.json`, and `download.json` with url, sha256 and fetch time):

```
uv run scripts/fetch_speekleash.py plwiki
uv run scripts/fetch_speekleash.py forum_kfd_corpus --out data/
```

## Cleaning

`pldict make_corpus` keeps the documents SpeakLeash labels HIGH quality, removes scraping artifacts, and writes `corpus/<dataset>/data.parquet` (`doc_id`, `source`, `text`) with a `meta.json`. Up-to-date datasets are skipped; `--force` rebuilds them.

```
uv run pldict make_corpus data/*/
```

## Counting

`pldict make_counts` tokenizes and counts each given dataset directory, one after another, into `counts/<dataset>/` . Datasets already counted with the current tokenizer are skipped; `--force` recounts them.

```
uv run pldict make_counts data/plwiki data/gowork
uv run pldict make_counts data/*/
```

## Building the wordlist

`pldict combine` sums the counts of the given datasets and writes `out/main_pl.combined`, plus `out/main_pl.json` with the dataset metadata.

```
uv run pldict combine counts/plwiki counts/gowork
uv run pldict combine counts/*/
```

