# English-to-Urdu Translator

A work-in-progress English-to-Urdu machine translation project. It includes
scripts to download and prepare the OPUS-100 English–Urdu dataset, train
subword tokenizers, and build the LSTM sequence-to-sequence model.

## Project structure

- `models/lstm.py` — encoder, decoder, and batch-first LSTM Seq2Seq model.
- `src/data/download.py` — downloads the `Helsinki-NLP/opus-100` English–Urdu
  dataset.
- `src/data/preprocess.py` — normalizes text, filters invalid pairs, and saves
  the processed dataset.
- `src/data/train_tokenizer.py` — trains English and Urdu BPE tokenizers.
- `src/data/translation_dataset.py` — PyTorch dataset and batching utilities.
- `tokenizers/` — saved English and Urdu tokenizer JSON files.
- `data/` — local downloaded and processed datasets (not tracked by Git).

## Requirements

- Python 3.10 or newer
- PyTorch
- Hugging Face Datasets
- Hugging Face Tokenizers

Install the Python packages in your environment:

```bash
python -m pip install torch datasets tokenizers
```

## Data preparation

Run these commands from the repository root:

```bash
python src/data/download.py
python src/data/preprocess.py
python src/data/train_tokenizer.py
```

The scripts save the downloaded dataset under `data/raw/`, the cleaned dataset
under `data/processed/`, and tokenizer files under `tokenizers/`.

## Model

`models/lstm.py` provides `Encoder`, `Decoder`, and `Seq2Seq` modules. The
Seq2Seq forward pass accepts source and target token ID tensors, and returns
logits for target positions after the initial start-of-sequence token. A
training loop, inference interface, and trained model weights are not currently
included.
