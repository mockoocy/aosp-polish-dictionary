# pldict

Builds a Polish dictionary for AOSP-based keyboards (FUTO Keyboard, HeliBoard) from real word and bigram counts, weighted towards how people actually type.

## Getting data

`scripts/fetch_speekleash.py` downloads one [SpeakLeash](https://speakleash.org) dataset into `downloads/<dataset>/` (`data.jsonl.zst`, `manifest.json`, and `download.json` with url, sha256 and fetch time):

```
uv run scripts/fetch_speekleash.py plwiki
uv run scripts/fetch_speekleash.py forum_kfd_corpus --out data/
```
