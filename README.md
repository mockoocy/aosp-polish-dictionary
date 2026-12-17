# pldict

Builds a Polish dictionary for AOSP-based keyboards (FUTO Keyboard, HeliBoard) from real word and bigram counts, weighted towards how people actually type.

## Getting data

`scripts/fetch_speekleash.py` downloads one [SpeakLeash](https://speakleash.org) dataset into `downloads/<dataset>/` (`data.jsonl.zst`, `manifest.json`, and `download.json` with url, sha256 and fetch time):

```
uv run scripts/fetch_speekleash.py plwiki
uv run scripts/fetch_speekleash.py forum_kfd_corpus --out data/
```

## Cleaning

`pldict make_corpus` normalizes and deduplicates text.
Afterwards whole corpus can be built with: 
```
uv run pldict make_corpus data/*/
```

## Splitting

`pldict make_splits` splits every corpus into the same train / test / validation fractions and writes one combined file per split to `splits/`.

```
uv run pldict make_splits corpus/*/ --train 0.9 --test 0.05 --seed 0
```

## Counting

`pldict make_counts` tokenizes and counts every source of every split into `counts/<split>/<source>/`. Directories already counted from the same splits and corpus with the current counts version are skipped.

```
uv run pldict make_counts
```

## Building the wordlist

`pldict combine` sums the counts of the given directories and writes `out/v<version>/main_pl.combined`, plus `main_pl.json` with their metadata. Use the train split only:

```
uv run pldict combine counts/train/*/
```

