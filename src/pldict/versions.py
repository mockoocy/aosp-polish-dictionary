"""Versions of the logic behind each stored output.

Bump one when its step would write something different for the same input.
Every output records the versions it was built with.
"""

CORPUS = 2  # clean.py, dedup.py, corpus.py -> corpus/
SPLITS = 1  # split.py -> splits/
COUNTS = 3  # dict/tokenizer.py, dict/counts.py -> counts/<split>/<source>/
DICT = 5  # dict/combine.py -> out/v5/
TOKENIZER = 2  # predict/tokenizer.py, predict/futo.py -> tokenizers/<name>/
