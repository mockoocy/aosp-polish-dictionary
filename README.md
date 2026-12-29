# pldict

## Using the Artifacts

**Hugging Face** downloads:
- [Polish dictionary (.dict)](https://huggingface.co/datasets/Mockini/pldict)
- [FUTO language model (.gguf)](https://huggingface.co/Mockini/pldict-lm)

These can be then added from FUTO keyboard settings:
`Languages & Models -> polski (Polska) -> Dictionary / Transformer Model`
And select the `.dict` or the `.gguf` file accordingly.

You may tune the Transformer LM strength under
`Text Prediction -> Advanced Parameters`.
That's because the LM has problems with recognising diacritics.
I have trained it before correcting the words to include them, and FUTO keyboard
currently strips them from the input anyway. I don't currently plan on retraining the model
until [the new prediction system](https://github.com/futo-org/android-keyboard/issues/1212#issuecomment-6894477285) drops.


## About the Project

This is a project used to create .dict files for AOSP keyboards such as
the [FUTO Keyboard](https://github.com/futo-org/android-keyboard) or
[HeliBoard](https://github.com/HeliBorg/HeliBoard).


Most of the projects I have seen use pure n-gram frequency data, which are mostly
easy to find online, e.g. [KWJP](https://github.com/ipipan/kwjp100-varia/tree/main/freqlists).
This project uses data scraped by the [SpeakLeash](https://speakleash.org) project.
The idea was to have the autocomplete be closer to real typing patterns, since
the ready corpora don't seem to contain various phrases used in spoken
Polish, that can be found in mine:

```plaintext
 word=odjaniepawla,f=34
 word=xDD,f=92
 word=xDDD,f=81
 word=xDDDD,f=66
 word=xDDDDD,f=56
 word=xDDDDDD,f=52
 word=xDDDDDDD,f=46
 word=xDDDDDDDD,f=42
 word=xDDDDDDDDD,f=40
 word=xDDDDDDDDDD,f=36
 word=xDDDDDDDDDDD,f=39
 word=xDDDDDDDDDDDD,f=29
 word=xDDDDDDDDDDDDD,f=32
 word=xDDDDDDDDDDDDDDDD,f=31
 word=Śpiulkolot,f=29
 word=slay,f=39
```

The dictionary is built from around 1.3 billion words, with rather minimal pruning.
There is one correction step involving restoring diacritics in the word, by
seeking candidates from a dictionary reference.
This is not alleviated in the Language Model though, as FUTO strips
them from the transformer's input.
This is also worth noting that mine does differentiate between capital
and non-capital letters, albeit I am not sure if that would be the way to go
forward. Essentially I'd love to have some free time to make ablations.


## Setup

- Install: `uv sync`
- List commands: `uv run pldict --help`
- List a command's options: `uv run pldict <command> --help`

Needed only for some steps:

- `pldict combine`: Java and `dicttool_aosp.jar` (not in this repo, distributed e.g. there https://codeberg.org/Helium314/aosp-dictionaries)
- training and evaluating the model: a CUDA GPU
- `pldict export_gguf`: a llama.cpp checkout and `llama-quantize` in `PATH`.

## Prepare the Data

Needed for both the dictionary and the model.

### 1. Download a Dataset

```
uv run pldict fetch_speakleash plwiki
```

Writes: `data/plwiki/`
Datasets are available there: https://speakleash.org/dashboard/

### 2. Clean and Deduplicate

```
uv run pldict make_corpus data/*/
```

- Writes: `corpus/<dataset>/`

### 3. Split into Train / Test / Validation

I made some splits for some future experiments where I could
compare between different set of settings for dict / model.


```
uv run pldict make_splits corpus/*/ --train 0.9 --test 0.05 --seed 0
```

- Writes: `splits/{train,test,validation}.parquet`
- Validation gets remaining data.

## Build the Dictionary

### 1. Count Words and Bigrams

```
uv run pldict make_counts
```

- Writes: `counts/<split>/<dataset>/`

### 1a. Build Diacritic Correction Tables (Optional)

```
uv run pldict make_diacritics counts/train sgjp-20261115.tab
```

Download and unpack the [SGJP inflection table](https://download.sgjp.pl/morfeusz/20261115/sgjp-20261115.tab.gz) before running this command.

- Writes: `diacritics/`

### 1b. Restore Polish Diacritics and Recount

```
uv run pldict correct_splits splits diacritics
uv run pldict make_counts splits-corrected --output-dir counts-corrected
```

- Writes: `splits-corrected/` and `counts-corrected/`
- Use `counts-corrected/train/*/` in the next step.

### 2. Build the Wordlist

```
uv run pldict combine counts/train/*/ --output-dir out/v5-train
```

Writes the `out/v5-train/main_pl.combined` file, plus some other auxiliary
files like metadata or frequency data needed for other steps.

### 3. Evaluate It

```
uv run pldict evaluate_dict out/v5-train/main_pl.combined counts/validation/*/
```

- Prints: top-1 and top-3 accuracy after 0, 1, 2 and 3 typed letters.
- Reads the `.parquet` files next to `main_pl.combined`.

### 4. Convert It To `.dict`

```
java -jar dicttool_aosp.jar makedict -s out/v5-train/main_pl.combined -d out/v5-train/main_pl.dict
```

## Build the Language Model

### 1. Train the Tokenizer
The choice of tokenizer is determined by FUTO. It uses `SentencePiece`
with a vocabulary size of 15008. Hence, this is the default:
  
```
uv run pldict train_tokenizer
```

Writes: `tokenizers/spm15008/`

### 2. Encode the Splits

In order to prepare data for the training, each document may be tokenized
beforehand.
```
uv run pldict encode_splits tokenizers/spm15008
```

The data format is quite convoluted. Some data augmentation
has already been involved.
```python
>>> pl.read_parquet("test.parquet").head()
shape: (5, 3)
┌──────────────────┬───────────────┬────────────────┐
│ ids              ┆ keys          ┆ weights        │
│ ---              ┆ ---           ┆ ---            │
│ list[u16]        ┆ list[u8]      ┆ list[u8]       │
╞══════════════════╪═══════════════╪════════════════╡
│ [1, 174, … 176]  ┆ [22, 0, … 2]  ┆ [255, 0, … 0]  │
│ [1, 745, … 176]  ┆ [12, 0, … 1]  ┆ [255, 0, … 0]  │
│ [1, 1305, … 176] ┆ [13, 12, … 1] ┆ [228, 27, … 0] │
│ [1, 1566, … 176] ┆ [25, 0, … 2]  ┆ [255, 0, … 0]  │
│ [1, 585, … 572]  ┆ []            ┆ []             │
└──────────────────┴───────────────┴────────────────┘
```
- `ids` list of tokens.
- `keys` are character indices (a=0, z=25) for 4 most likely character per tap
- `weights` weight for each of the 4 characters.
For example in row 3 first character is ~89% `n` and 11% `m`.

The `keys` and `weights` are being generated stochastically, i.e. we assume
that for some key the tap happens off-centre of the key.
This is related to how FUTO does the predictions. The embeddings are
computed for neighbours to account for typos. Thus, the training also must reflect
that.
For each example the amount of known letters is randomized, empty lists
are related to pure next-word prediction.

This has some drawbacks. Namely training for many epochs does not currently
utilize the data augmentation. Ideally each epoch of the SSL training should
see slightly different data (i.e. different count of first letters, tap positions).


Writes: `encoded/spm15008/`

### 3. Train the Model

```
uv run pldict train_model encoded/spm15008 --output-dir models/v1 --rows 4096 --peak-lr 2e-3
```
May use `--shape tiny` flag to use very small model for testing whether the pipeline
works at all (should reduce loss, etc).
Model is currently saved at the end, because for now it was used for 1-epoch training
only. It is quite lengthy process sadly.

The model architecture follows the one shipped with FUTO.

### 4. Evaluate it

No `pldict` command for this yet:

```
uv run python - <<'PY'
from pathlib import Path
from pldict.predict.evaluate import evaluate
from pldict.predict.predictor import ModelPredictor

model = ModelPredictor(Path("models/v1/model"), Path("tokenizers/spm15008/tokenizer.model"))
print(evaluate(model, Path("splits")))
PY
```

- Prints: top-1, top-3 and MRR per dataset and number of typed letters
- Not directly comparable with `evaluate_dict`: the evaluated positions differ.

### 5. Export To `.gguf`

Get llama.cpp and build `llama-quantize` (once):

```
git clone https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build
cmake --build llama.cpp/build --target llama-quantize -j
export PATH="$PWD/llama.cpp/build/bin:$PATH"
```

Export:

```
uv run pldict export_gguf models/v1 --name "Polski v1"
```

- Writes: `models/v1/pl-q6_k.gguf`

## Rebuild

- Skipped when up to date, `--force` rebuilds: `make_corpus`, `make_splits`, `make_counts`, `train_tokenizer`, `encode_splits`
- Always run and overwrite: `fetch_speakleash`, `combine`, `train_model`, `export_gguf`

## Develop

- Test: `uv run --extra dev pytest`
- Lint: `uv run --extra dev ruff check`

