from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence


class Encoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        embedding_dim: int,
        hidden_dim: int,
        num_layers: int = 1,
        dropout: float = 0.1,
        padding_idx: int | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(
            input_dim,
            embedding_dim,
            padding_idx=padding_idx,
        )
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

    def forward(
        self,
        source: Tensor,
        source_lengths: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if source.ndim != 2:
            raise ValueError("source must have shape [batch, source_length]")

        embedded = self.dropout(self.embedding(source))
        if source_lengths is None:
            _, (hidden, cell) = self.lstm(embedded)
        else:
            if source_lengths.ndim != 1 or source_lengths.numel() != source.size(0):
                raise ValueError("source_lengths must contain one length per batch item")
            if torch.any(source_lengths <= 0):
                raise ValueError("source_lengths must all be positive")

            packed = pack_padded_sequence(
                embedded,
                source_lengths.to(device="cpu", dtype=torch.long),
                batch_first=True,
                enforce_sorted=False,
            )
            _, (hidden, cell) = self.lstm(packed)

        return hidden, cell


class Decoder(nn.Module):
    def __init__(
        self,
        output_dim: int,
        embedding_dim: int,
        hidden_dim: int,
        num_layers: int = 1,
        dropout: float = 0.1,
        padding_idx: int | None = None,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(
            output_dim,
            embedding_dim,
            padding_idx=padding_idx,
        )
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.output_projection = nn.Linear(hidden_dim, output_dim)

    def forward(
        self,
        input_token: Tensor,
        hidden: Tensor,
        cell: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if input_token.ndim != 1:
            raise ValueError("input_token must have shape [batch]")

        embedded = self.dropout(self.embedding(input_token.unsqueeze(1)))
        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        logits = self.output_projection(output.squeeze(1))
        return logits, hidden, cell


class Seq2Seq(nn.Module):
    """Batch-first LSTM seq2seq model with optional teacher forcing.

    ``forward`` returns logits for target positions after the initial
    start-of-sequence token, with shape
    ``[batch, target_length - 1, target_vocab_size]``.
    """

    def __init__(self, encoder: Encoder, decoder: Decoder) -> None:
        super().__init__()
        if encoder.hidden_dim != decoder.hidden_dim:
            raise ValueError("Encoder and decoder hidden dimensions must match")
        if encoder.num_layers != decoder.num_layers:
            raise ValueError("Encoder and decoder layer counts must match")

        self.encoder = encoder
        self.decoder = decoder

    def forward(
        self,
        source: Tensor,
        target: Tensor,
        teacher_forcing_ratio: float = 0.5,
        source_lengths: Tensor | None = None,
    ) -> Tensor:
        if source.ndim != 2 or target.ndim != 2:
            raise ValueError("source and target must have shape [batch, sequence_length]")
        if source.size(0) != target.size(0):
            raise ValueError("source and target batch sizes must match")
        if target.size(1) < 2:
            raise ValueError("target must include a start token and at least one target token")
        if not 0.0 <= teacher_forcing_ratio <= 1.0:
            raise ValueError("teacher_forcing_ratio must be between 0 and 1")

        hidden, cell = self.encoder(source, source_lengths)
        input_token = target[:, 0]
        step_logits: list[Tensor] = []

        for target_position in range(1, target.size(1)):
            logits, hidden, cell = self.decoder(input_token, hidden, cell)
            step_logits.append(logits)

            predicted_token = logits.argmax(dim=1)
            use_teacher = torch.rand(source.size(0), device=source.device) < teacher_forcing_ratio
            input_token = torch.where(
                use_teacher,
                target[:, target_position],
                predicted_token,
            )

        return torch.stack(step_logits, dim=1)