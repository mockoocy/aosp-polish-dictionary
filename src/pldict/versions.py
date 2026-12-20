"""Versions of the logic behind each stored output."""

CORPUS = 2  # clean.py, dedup.py, corpus.py -> corpus/
SPLITS = 1  # split.py -> splits/
COUNTS = 3  # dict/tokenizer.py, dict/counts.py -> counts/<split>/<source>/
DICT = 5  # dict/combine.py -> out/v5/
TOKENIZER = 2  # predict/tokenizer.py, predict/futo.py -> tokenizers/<name>/
ENCODED = 1  # predict/encode.py, predict/keyboard.py, futo.py -> encoded/<tokenizer>/
MODEL = 1  # predict/train.py -> models/<name>/
