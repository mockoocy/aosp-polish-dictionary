import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import transformers
    import sentencepiece as spm

    return (spm,)


@app.cell
def _(spm):
    sp = spm.SentencePieceProcessor(model_file="tokenizers/spm15008/tokenizer.model")

    sp.encode("Ala ma <XBU><CHAR_K><CHAR_O><CHAR_T><XBC>", add_bos=True)


@app.cell
def _():
    import polars as pl
    words = pl.DataFrame({
        "context": ["Ala mą", "Kót ma"],
        "word": ["ko", "Al"],
    })
    words
    return pl, words


@app.cell
def _(words):
    import string

    char_map = {
        char: f"<CHAR_{char.upper()}>" for char in string.ascii_lowercase + string.ascii_uppercase
    }


    words["context"].str.replace_many(char_map).str.replace_all("[^a-zA-Z_<>]", "")


@app.cell
def _(pl):

    pl.scan_parquet("/data/splits/validation.parquet").group_by("source").agg(
      docs=pl.len(), chars=pl.col("text").str.len_chars().sum(),
    ).sort("docs").collect()

    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
