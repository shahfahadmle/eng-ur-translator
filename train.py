from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from torch import nn

from models.lstm import Decoder, Encoder, Seq2Seq
from src.data.translation_dataset import get_dataloader


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, criterion, pad_id, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for source, target, source_lengths in loader:
            source = source.to(device)
            target = target.to(device)
            source_lengths = source_lengths.to(device)
            logits = model(
                source,
                target,
                teacher_forcing_ratio=0.0,
                source_len=source_lengths,
            )
            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                target[:, 1:].reshape(-1),
            )
            valid_tokens = target[:, 1:].ne(pad_id).sum().item()
            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens

    return total_loss / max(total_tokens, 1)


def train(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, validation_loader, test_loader, en_tokenizer, ur_tokenizer = (
        get_dataloader(
            prc_path=args.processed_path,
            tok_path=args.tokenizer_dir,
            batch_size=args.batch_size,
            max_len=args.max_len,
        )
    )

    encoder = Encoder(
        input_dim=len(en_tokenizer.get_vocab()),
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        padding_idx=en_tokenizer.token_to_id("[PAD]"),
    )
    decoder = Decoder(
        output_dim=len(ur_tokenizer.get_vocab()),
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layer=args.num_layers,
        dropout=args.dropout,
        padding_idx=ur_tokenizer.token_to_id("[PAD]"),
    )
    model = Seq2Seq(encoder, decoder).to(device)

    pad_id = ur_tokenizer.token_to_id("[PAD]")
    criterion = nn.CrossEntropyLoss(
        ignore_index=pad_id,
        label_smoothing=args.label_smoothing,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_validation_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_tokens = 0

        for source, target, source_lengths in train_loader:
            source = source.to(device)
            target = target.to(device)
            source_lengths = source_lengths.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                source,
                target,
                teacher_forcing_ratio=args.teacher_forcing,
                source_len=source_lengths,
            )
            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                target[:, 1:].reshape(-1),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            valid_tokens = target[:, 1:].ne(pad_id).sum().item()
            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens

        train_loss = total_loss / max(total_tokens, 1)
        validation_loss = evaluate(
            model,
            validation_loader,
            criterion,
            pad_id,
            device,
        )
        print(
            f"Epoch {epoch}/{args.epochs} "
            f"- train_loss={train_loss:.4f} "
            f"- validation_loss={validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            epochs_without_improvement = 0
            checkpoint = {
                "model_state": model.state_dict(),
                "config": vars(args),
            }
            torch.save(checkpoint, checkpoint_dir / "best_model.pt")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print(f"Early stopping after {epoch} epochs.")
            break

    best_checkpoint = torch.load(
        checkpoint_dir / "best_model.pt",
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(best_checkpoint["model_state"])
    test_loss = evaluate(model, test_loader, criterion, pad_id, device)
    print(f"Test loss: {test_loss:.4f}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-path", default="data/processed")
    parser.add_argument("--tokenizer-dir", default="tokenizers")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--teacher-forcing", type=float, default=0.5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
