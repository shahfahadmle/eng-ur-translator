from collections.abc import Iterator, Mapping
from pathlib import Path

from datasets import Dataset, DatasetDict, load_from_disk
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer

DATA_PATH = Path("data/processed")
TOKENIZER_DIR = Path("tokenizers")
VOCAB_SIZE = 16_000
SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]


def iter_texts(dataset: Dataset, column: str) -> Iterator[str]:
    for example in dataset:
        if not isinstance(example, Mapping):
            raise TypeError("Expected dataset rows to be mappings")
        text = example[column]
        if not isinstance(text, str):
            raise TypeError(f"Expected string values in column {column!r}")
        yield text


def train_tokenizer(dataset: Dataset, column: str) -> Tokenizer:
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
    )
    tokenizer.train_from_iterator(
        iter_texts(dataset, column),
        trainer=trainer,
        length=len(dataset),
    )
    return tokenizer


def main() -> None:
    loaded_dataset = load_from_disk(str(DATA_PATH))
    if not isinstance(loaded_dataset, DatasetDict):
        raise TypeError(
            f"Expected a DatasetDict at {str(DATA_PATH)!r}, "
            f"got {type(loaded_dataset).__name__}"
        )
    if "train" not in loaded_dataset:
        raise ValueError(f"No 'train' split found in {str(DATA_PATH)!r}")

    training_data = loaded_dataset["train"]
    missing_columns = {"en", "ur"} - set(training_data.column_names)
    if missing_columns:
        raise ValueError(
            f"Training split is missing required columns: {', '.join(sorted(missing_columns))}"
        )

    TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
    for language in ("en", "ur"):
        print(f"Training {language} tokenizer on {len(training_data)} examples...")
        tokenizer = train_tokenizer(training_data, language)
        output_path = TOKENIZER_DIR / f"{language}_tokenizer.json"
        tokenizer.save(str(output_path))
        print(f"Saved {language} tokenizer to {output_path}.")


if __name__ == "__main__":
    main()
