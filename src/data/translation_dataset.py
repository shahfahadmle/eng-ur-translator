from __future__ import annotations

from pathlib import Path

import torch
from datasets import load_from_disk
from tokenizers import Tokenizer
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


def get_special_ids(tokenizer: Tokenizer) -> dict[str, int]:
    ids = {
        "pad": tokenizer.token_to_id("[PAD]"),
        "unk": tokenizer.token_to_id("[UNK]"),
        "bos": tokenizer.token_to_id("[BOS]"),
        "eos": tokenizer.token_to_id("[EOS]"),
    }
    missing = [name for name, token_id in ids.items() if token_id is None]
    if missing:
        raise ValueError(
            f"Tokenizer is missing special tokens: {', '.join(missing)}"
        )
    return ids


class TranslationDataset(Dataset):
    def __init__(self, hf_split, en_tokenizer, ur_tokenizer, max_len=64):
        super().__init__()
        self.data = hf_split
        self.en_tokenizer = en_tokenizer
        self.ur_tokenizer = ur_tokenizer
        self.max_len = max_len

        if max_len < 2:
            raise ValueError("max_len must include BOS and EOS tokens")

        self.en_special = get_special_ids(en_tokenizer)
        self.ur_special = get_special_ids(ur_tokenizer)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx):
        en_sentence = self.data[idx]["en"]
        ur_sentence = self.data[idx]["ur"]

        if not isinstance(en_sentence, str) or not isinstance(ur_sentence, str):
            raise TypeError("Source and target examples must contain strings")

        en_ids = self.en_tokenizer.encode(en_sentence).ids
        ur_ids = self.ur_tokenizer.encode(ur_sentence).ids

        en_ids = en_ids[: max(0, self.max_len - 2)]
        ur_ids = ur_ids[: max(0, self.max_len - 2)]

        source = [self.en_special["bos"]] + en_ids + [self.en_special["eos"]]
        target = [self.ur_special["bos"]] + ur_ids + [self.ur_special["eos"]]

        return (
            torch.tensor(source, dtype=torch.long),
            torch.tensor(target, dtype=torch.long),
        )


def collate_fn(batch):
    source_batch, target_batch = zip(*batch)
    source_lengths = torch.tensor(
        [len(source) for source in source_batch],
        dtype=torch.long,
    )
    source_padded = pad_sequence(
        source_batch,
        batch_first=True,
        padding_value=0,
    )
    target_padded = pad_sequence(
        target_batch,
        batch_first=True,
        padding_value=0,
    )

    return source_padded, target_padded, source_lengths


def make_collate_fn(source_pad_id: int, target_pad_id: int):
    def collate(batch):
        source_batch, target_batch = zip(*batch)
        source_lengths = torch.tensor(
            [len(source) for source in source_batch],
            dtype=torch.long,
        )
        source_padded = pad_sequence(
            source_batch,
            batch_first=True,
            padding_value=source_pad_id,
        )
        target_padded = pad_sequence(
            target_batch,
            batch_first=True,
            padding_value=target_pad_id,
        )
        return source_padded, target_padded, source_lengths

    return collate


def get_dataloader(
    prc_path="data/processed",
    tok_path="tokenizers",
    batch_size=128,
    max_len=64,
):
    dataset = load_from_disk(prc_path)
    en_tok = Tokenizer.from_file(str(Path(tok_path) / "en_tokenizer.json"))
    ur_tok = Tokenizer.from_file(str(Path(tok_path) / "ur_tokenizer.json"))

    split_names = ("train", "validation", "test")
    missing = [name for name in split_names if name not in dataset]
    if missing:
        raise ValueError(f"Missing dataset splits: {', '.join(missing)}")

    train_ds = TranslationDataset(dataset["train"], en_tok, ur_tok, max_len)
    validation_ds = TranslationDataset(dataset["validation"], en_tok, ur_tok, max_len)
    test_ds = TranslationDataset(dataset["test"], en_tok, ur_tok, max_len)
    batch_collate = make_collate_fn(
        en_tok.token_to_id("[PAD]"),
        ur_tok.token_to_id("[PAD]"),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=batch_collate,
        pin_memory=torch.cuda.is_available(),
    )
    validation_loader = DataLoader(
        validation_ds,
        batch_size=batch_size,
        collate_fn=batch_collate,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        collate_fn=batch_collate,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, validation_loader, test_loader, en_tok, ur_tok


