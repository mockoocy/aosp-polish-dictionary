"""The trained model as a WordPredictor, asked the way the keyboard asks it.

Nothing typed: `<s> context ` and the model continues until a word ends.
Letters typed: `<s> context <XBU> <CHAR_*>... <XBC>` and it continues until <XEC>.
Typed letters are exact key presses: a tap in the middle of a key mixes to exactly
that key (keyboard.mixes), so each letter is its plain <CHAR_*> token.
A beam search over word pieces, with punctuation and special tokens banned, gives
the most likely whole words.
"""

from itertools import batched
from typing import TYPE_CHECKING

import polars as pl
import sentencepiece as spm
import torch
from transformers import LlamaForCausalLM

from pldict.futo import to_futo_input
from pldict.predict.futo import FUTO_IDS

if TYPE_CHECKING:
    from pathlib import Path

XEC = FUTO_IDS["<XEC>"]
PIECES = 10  # longest suggestion in word pieces, with ▁ and <XEC>
TOP = 3


class ModelPredictor:
    """Top words from a model trained by train.py."""

    def __init__(
        self,
        model: Path,
        tokenizer: Path,
        *,
        beams: int = 8,
        batch: int = 64,
    ) -> None:
        self.sp = spm.SentencePieceProcessor(model_file=str(tokenizer))
        self.net = LlamaForCausalLM.from_pretrained(model).cuda().eval()
        self.beams, self.batch = beams, batch
        sp = self.sp
        pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
        plain = [
            not (sp.is_control(i) or sp.is_unknown(i) or sp.is_byte(i))
            and not (p.startswith("<") and p.endswith(">"))  # <XBU>, <CHAR_A>, ...
            and not p.startswith("_EV")
            for i, p in enumerate(pieces)
        ]
        word = [ok and (p == "▁" or any(c.isalpha() for c in p)) for ok, p in zip(plain, pieces, strict=True)]
        self.banned = [i for i, ok in enumerate(word) if not ok]
        self.ends = [i for i, p in enumerate(pieces) if word[i] and p.endswith("▁")]

    def predict(self, context: pl.Series, typed: pl.Series) -> pl.Series:
        asked = pl.DataFrame({"context": context, "typed": typed})
        prompts = asked.select(to_futo_input(pl.col("context"), pl.col("typed")))
        ids = self.sp.encode(prompts.to_series().to_list(), add_bos=True)
        found: list[list[str]] = [[] for _ in ids]
        nothing = (typed == "").to_list()
        for next_word, eos in ((True, self.ends), (False, [XEC])):
            banned = [i for i in self.banned if i not in eos]
            rows = [i for i, n in enumerate(nothing) if n == next_word]
            rows.sort(key=lambda i: len(ids[i]))  # less padding
            for chunk in batched(rows, self.batch):
                words = self._words([ids[i] for i in chunk], eos, banned)
                for i, w in zip(chunk, words, strict=True):
                    found[i] = w
        return pl.Series(found, dtype=pl.List(pl.String))

    @torch.no_grad()
    def _words(
        self,
        prompts: list[list[int]],
        eos: list[int],
        banned: list[int],
    ) -> list[list[str]]:
        """Up to TOP distinct finished words per prompt, most likely first."""
        width = max(map(len, prompts))
        pad = torch.tensor([width - len(p) for p in prompts])
        ids = torch.tensor([[0] * (width - len(p)) + p for p in prompts]).cuda()
        mask = (torch.arange(width)[None] >= pad[:, None]).long().cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.net.generate(
                input_ids=ids,
                attention_mask=mask,
                num_beams=self.beams,
                num_return_sequences=self.beams,
                max_new_tokens=PIECES,
                length_penalty=0.0,  # rank by the word's probability
                do_sample=False,
                eos_token_id=eos,
                pad_token_id=0,
                suppress_tokens=banned,
            )
        ends = set(eos)
        result = []
        for hypotheses in out[:, width:].reshape(len(prompts), self.beams, -1).tolist():
            words: list[str] = []
            for h in hypotheses:
                stop = next((j for j, t in enumerate(h) if t in ends), None)
                if stop is None:
                    continue  # no word end within PIECES
                text = self.sp.decode([t for t in h[: stop + 1] if t != XEC]).strip()
                if text and text.lower() not in {w.lower() for w in words}:
                    words.append(text)
            result.append(words[:TOP])
        return result
