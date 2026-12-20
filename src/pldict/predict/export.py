"""A trained model as a GGUF file that FUTO Keyboard loads."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import gguf
from gguf.scripts.gguf_new_metadata import MetadataDetails, copy_with_new_metadata

# FUTO English v1 also has xc0_swipe_typing_v1; there is no swipe training here.
FEATURES = "base_v1 inverted_space xbu_char_autocorrect_v1 char_embed_mixing_v1"


def futo_metadata(
    tokenizer: bytes,
    name: str,
    history: str,
) -> dict[str, MetadataDetails]:
    """The keys FUTO Keyboard reads besides llama's own."""
    t = gguf.GGUFValueType
    return {
        "general.name": MetadataDetails(t.STRING, name),
        "keyboardlm.languages": MetadataDetails(t.STRING, "pl"),
        "keyboardlm.finetuning_count": MetadataDetails(t.UINT32, 0),
        "keyboardlm.history": MetadataDetails(t.STRING, history),
        "keyboardlm.features": MetadataDetails(t.STRING, FEATURES),
        "keyboardlm.ext_tokenizer_type": MetadataDetails(t.STRING, "sentencepiece"),
        # bytes are written as a UINT8 array, as the keyboard expects
        "keyboardlm.ext_tokenizer_data": MetadataDetails(t.ARRAY, tokenizer),
    }


def export_gguf(  # noqa: PLR0913
    model: Path,
    tokenizer: Path,
    llama_cpp: Path,
    out: Path,
    *,
    name: str,
    history: str,
    quant: str = "Q6_K",
) -> None:
    """Write a model trained by train_model as a quantized GGUF for FUTO Keyboard.

    Args:
        model: The model/ directory of a training output (config + safetensors).
        tokenizer: The tokenizer.model it was trained with.
        llama_cpp: A llama.cpp checkout, for convert_hf_to_gguf.py and its gguf-py.
            llama-quantize must be in PATH.
        out: The .gguf to write.
        name: general.name, shown in the keyboard.
        history: keyboardlm.history.
        quant: A llama-quantize type; FUTO's English model is Q6_K.
    """
    if not (quantize := shutil.which("llama-quantize")):
        msg = "llama-quantize is not in PATH; build it from llama.cpp"
        raise FileNotFoundError(msg)
    metadata = futo_metadata(tokenizer.read_bytes(), name, history)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copytree(model, work / "hf")
        shutil.copy(tokenizer, work / "hf" / "tokenizer.model")  # the converter's vocab
        f16, futo = work / "f16.gguf", work / "futo.gguf"
        convert = [sys.executable, llama_cpp / "convert_hf_to_gguf.py", work / "hf"]
        # No shell is involved; the paths are the user's own.
        subprocess.run([*convert, "--outtype", "f16", "--outfile", f16], check=True)  # noqa: S603
        reader = gguf.GGUFReader(f16)
        writer = gguf.GGUFWriter(futo, arch="llama", endianess=reader.endianess)
        copy_with_new_metadata(reader, writer, metadata, remove_metadata=[])
        subprocess.run([quantize, futo, out, quant], check=True)  # noqa: S603
    if missing := set(metadata) - set(gguf.GGUFReader(out).fields):
        msg = f"{out} lacks {sorted(missing)} after quantizing"
        raise ValueError(msg)
