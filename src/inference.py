from __future__ import annotations

from pathlib import Path

import torch
from tokenizers import Tokenizer

from models.lstm import Decoder, Encoder, Seq2Seq
from src.data.text_normalizer import clean_english


class Translator:
    def __init__(
        self,
        checkpoint_path: str | Path = "checkpoints/best_model.pt",
        tokenizer_dir: str | Path = "tokenizers",
        device: str | None = None,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}. Run train.py first."
            )

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        config = checkpoint["config"]
        self.max_len = int(config["max_len"])

        tokenizer_dir = Path(tokenizer_dir)
        self.en_tokenizer = Tokenizer.from_file(
            str(tokenizer_dir / "en_tokenizer.json")
        )
        self.ur_tokenizer = Tokenizer.from_file(
            str(tokenizer_dir / "ur_tokenizer.json")
        )

        encoder = Encoder(
            input_dim=len(self.en_tokenizer.get_vocab()),
            embedding_dim=int(config["embedding_dim"]),
            hidden_dim=int(config["hidden_dim"]),
            num_layers=int(config["num_layers"]),
            dropout=0.0,
            padding_idx=self.en_tokenizer.token_to_id("[PAD]"),
        )
        decoder = Decoder(
            output_dim=len(self.ur_tokenizer.get_vocab()),
            embedding_dim=int(config["embedding_dim"]),
            hidden_dim=int(config["hidden_dim"]),
            num_layer=int(config["num_layers"]),
            dropout=0.0,
            padding_idx=self.ur_tokenizer.token_to_id("[PAD]"),
        )
        self.model = Seq2Seq(encoder, decoder).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    def translate(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        text = clean_english(text)
        if not text:
            raise ValueError("text must not be empty")

        bos_id = self.en_tokenizer.token_to_id("[BOS]")
        eos_id = self.en_tokenizer.token_to_id("[EOS]")
        ids = self.en_tokenizer.encode(text).ids[: self.max_len - 2]
        source_ids = [bos_id] + ids + [eos_id]
        source = torch.tensor([source_ids], dtype=torch.long, device=self.device)
        lengths = torch.tensor([len(source_ids)], dtype=torch.long)

        ur_bos_id = self.ur_tokenizer.token_to_id("[BOS]")
        ur_eos_id = self.ur_tokenizer.token_to_id("[EOS]")
        generated = self.model.translate(
            source,
            lengths,
            ur_bos_id,
            ur_eos_id,
            max_length=self.max_len,
        )[0].tolist()

        return self.ur_tokenizer.decode(
            generated,
            skip_special_tokens=True,
        )
