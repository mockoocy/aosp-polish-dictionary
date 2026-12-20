"""Training the keyboard model on examples in FUTO's format.

The inputs are assumed to be encoded first
with encode_splits command."""

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import torch
from tqdm import tqdm
from transformers import LlamaConfig, LlamaForCausalLM, get_wsd_schedule

from pldict import versions
from pldict.predict.encode import LENGTH
from pldict.predict.futo import FUTO_IDS

if TYPE_CHECKING:
    from pathlib import Path

PAD, BOS = 0, 1
XBU, XBC = FUTO_IDS["<XBU>"], FUTO_IDS["<XBC>"]
CHAR_A, CHAR_Z = FUTO_IDS["<CHAR_A>"], FUTO_IDS["<CHAR_Z>"]
# hidden size, layers, feed-forward size, heads: FUTO English v1, and a tiny one
# to check that training works at all
SHAPES = {"futo": (512, 8, 1024, 8), "tiny": (64, 2, 128, 1)}


@dataclass(frozen=True, slots=True)
class Examples:
    """A split's examples back to back; the *_starts say where each one starts."""

    ids: np.ndarray  # uint16
    id_starts: np.ndarray  # int64, one more than examples
    keys: np.ndarray  # uint8 (taps, 4): letter indices of each tap's mix
    weights: np.ndarray  # float32 (taps, 4)
    tap_starts: np.ndarray  # int64, one more than examples


def llama(shape: str, vocab_size: int) -> LlamaForCausalLM:
    hidden, layers, ff, heads = SHAPES[shape]
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden,
        num_hidden_layers=layers,
        intermediate_size=ff,
        num_attention_heads=heads,
        tie_word_embeddings=False,
    )
    return LlamaForCausalLM(config)


def load_examples(path: Path) -> Examples:
    frame = pl.read_parquet(path)

    def starts(lengths: pl.Series) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(lengths.to_numpy(), dtype=np.int64)])

    def flat(column: str) -> np.ndarray:  # empty lists explode to nulls
        return frame[column].explode().drop_nulls().to_numpy().reshape(-1, 4)

    return Examples(
        ids=frame["ids"].explode().to_numpy(),
        id_starts=starts(frame["ids"].list.len()),
        keys=flat("keys"),
        weights=flat("weights").astype(np.float32) / 255,
        tap_starts=starts(frame["keys"].list.len() // 4),
    )


def batch(ex: Examples, rows: np.ndarray) -> tuple[torch.Tensor, ...]:
    """Ids padded to LENGTH (rows, LENGTH), and the taps (rows, most taps, 4)."""
    start, end = ex.id_starts[rows], ex.id_starts[rows + 1]
    pos = start[:, None] + np.arange(LENGTH)
    ids = np.where(pos < end[:, None], ex.ids[np.minimum(pos, len(ex.ids) - 1)], PAD)
    start, end = ex.tap_starts[rows], ex.tap_starts[rows + 1]
    pos = start[:, None] + np.arange(max(1, (end - start).max()))
    valid = pos < end[:, None]
    pos = np.minimum(pos, len(ex.keys) - 1)
    weights = np.where(valid[..., None], ex.weights[pos], 0.0)
    arrays = (ids.astype(np.int64), ex.keys[pos].astype(np.int64), weights, valid)
    return tuple(torch.from_numpy(a) for a in arrays)


def embed(
    model: LlamaForCausalLM,
    ids: torch.Tensor,
    keys: torch.Tensor,
    weights: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Token embeddings; each <CHAR_*> becomes its tap's key mix, as in the app."""
    table = model.get_input_embeddings().weight
    mixed = (weights[..., None] * table[CHAR_A + keys]).sum(-2)
    typed = (ids >= CHAR_A) & (ids <= CHAR_Z)
    return table[ids].masked_scatter(typed[..., None], mixed[valid])


def labels(ids: torch.Tensor) -> torch.Tensor:
    """Everything is a target except BOS, padding and what the user typed."""
    typed = ((ids >= CHAR_A) & (ids <= CHAR_Z)) | (ids == XBU) | (ids == XBC)
    return ids.masked_fill(typed | (ids == PAD) | (ids == BOS), -100)


def loss(run: torch.nn.Module, model: LlamaForCausalLM, inputs: tuple) -> torch.Tensor:
    ids, keys, weights, valid = (t.cuda() for t in inputs)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = embed(model, ids, keys, weights, valid)
        return run(inputs_embeds=x, labels=labels(ids)).loss


@torch.no_grad()
def evaluate(run: torch.nn.Module, model: LlamaForCausalLM, batches: list) -> float:
    """Mean loss over fixed batches; pass the compiled model (no fp32 logit copies)."""
    run.eval()
    losses = [loss(run, model, b) for b in batches]
    run.train()
    return torch.stack(losses).mean().item()


def train(  # noqa: PLR0913
    encoded: Path,
    out: Path,
    *,
    shape: str = "futo",
    rows: int = 160,
    peak_lr: float = 6e-4,
    warmup: int = 500,
    decay: float = 0.2,
    seed: int = 0,
    log_every: int = 100,
) -> None:
    """Train once through encoded/train, then save into out/ and evaluate.

    Nothing is saved before the end: an interrupted run starts over.

    Args:
        encoded: Written by encode_splits.
        out: Gets model/ (HF format) and meta.json.
        shape: A key of SHAPES.
        rows: Examples per step.
        peak_lr: Learning rate after warm-up, before the decay.
        warmup: Steps.
        decay: Share of the steps, at the end, over which lr falls to 0.
        seed: Of the initial weights and the example order.
        log_every: Steps between loss readings, which wait for the GPU.
    """
    settings = {
        "shape": shape,
        "rows": rows,
        "peak_lr": peak_lr,
        "warmup": warmup,
        "decay": decay,
        "seed": seed,
    }
    meta = json.loads((encoded / "meta.json").read_text())
    examples = load_examples(encoded / "train.parquet")
    order = np.random.default_rng(seed).permutation(len(examples.id_starts) - 1)
    steps = len(order) // rows
    val = load_examples(encoded / "validation.parquet")
    val_rows = np.random.default_rng(1).permutation(len(val.id_starts) - 1)
    val_batches = [batch(val, val_rows[i * rows : (i + 1) * rows]) for i in range(20)]

    torch.manual_seed(seed)
    model = llama(shape, meta["tokenizer"]["settings"]["vocab_size"]).cuda()
    opt = torch.optim.AdamW(model.parameters(), peak_lr, weight_decay=0.1, fused=True)
    decay_steps = round(decay * steps)
    schedule = get_wsd_schedule(opt, warmup, decay_steps, steps, decay_type="linear")
    run = torch.compile(model)
    with tqdm(total=steps * rows, unit="ex", unit_scale=True) as bar:
        for step in range(steps):
            chosen = order[step * rows : (step + 1) * rows]
            value = loss(run, model, batch(examples, chosen))
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
            opt.zero_grad(set_to_none=True)
            bar.update(rows)
            if step % log_every == 0:
                bar.set_postfix(loss=f"{value.item():.3f}")

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out / "model")  # for GGUF conversion later
    record = {
        "model_version": versions.MODEL,
        "settings": settings,
        "val_loss": evaluate(run, model, val_batches),
        "encoded": meta,
    }
    (out / "meta.json").write_text(json.dumps(record, indent=2) + "\n")
