# English-to-Urdu Translator

A complete PyTorch LSTM translation project using the OPUS-100 English–Urdu
dataset.

## Project structure

- `models/lstm.py` - encoder, decoder, Seq2Seq model, and greedy generation.
- `src/data/` - download, preprocessing, tokenization, splitting, and batching.
- `train.py` - training, validation, early stopping, and checkpoints.
- `src/inference.py` - load a checkpoint and translate English text.
- `app.py` - FastAPI translation API and static frontend.
- `frontend/index.html` - browser interface.
- `tokenizers/` - trained English and Urdu tokenizers.
- `checkpoints/` - trained model weights.

## Setup

Python 3.10 or newer is required.

```bash
python -m pip install -r requirements.txt
```

## Data preparation

```bash
python src/data/download.py
python src/data/preprocess.py
python src/data/train_tokenizer.py
```

## Training

```bash
python train.py
```

Useful overrides:

```bash
python train.py --epochs 20 --batch-size 64 --hidden-dim 512 --num-layers 2
```

The best validation checkpoint is saved to `checkpoints/best_model.pt`.

## Run the web application

```bash
python -m uvicorn app:app --reload
```

Open `http://127.0.0.1:8000`.

API documentation is available at `http://127.0.0.1:8000/docs`.

## Translation API

```text
POST /translate
Content-Type: application/json

{"text":"How are you?"}
```

## Python inference

```python
from src.inference import Translator

translator = Translator()
print(translator.translate("How are you?"))
```
