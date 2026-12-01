import torch
from datasets import Dataset
from models.lstm import Decoder, Encoder, Seq2Seq

from src.data.text_normalizer import clean_english, clean_urdu
from src.data.vocabulary import EOS_TOKEN, PAD_TOKEN, UNK_TOKEN, Vocabulary
from src.data.split_dataset import remove_duplicate_pairs


def test_normalizers_trim_whitespace_and_remove_control_characters():
    assert clean_english("  Hello,\tworld!\n") == "Hello, world!"
    assert clean_urdu("  سلام\u200b دنیا  ") == "سلام دنیا"


def test_vocabulary_contains_special_tokens_and_unknown_mapping():
    vocabulary = Vocabulary.from_tokens(["hello", "world"])

    assert vocabulary.token_to_id[PAD_TOKEN] == 0
    assert vocabulary.token_to_id[UNK_TOKEN] == 1
    assert vocabulary.token_to_id[EOS_TOKEN] == 3
    assert vocabulary.encode(["hello", "missing"]) == [4, vocabulary.unk_id]


def test_padding_lengths_match_source_sequences():
    source = torch.tensor([2, 4, 5])
    target = torch.tensor([3, 6, 7])
    from src.data.translation_dataset import collate_fn

    source_padded, target_padded, lengths = collate_fn(
        [(source, target), (torch.tensor([2, 4]), torch.tensor([3]))]
    )

    assert source_padded.shape == (2, 3)
    assert target_padded.shape == (2, 3)
    assert lengths.tolist() == [3, 2]


def test_duplicate_pairs_are_removed():
    dataset = Dataset.from_dict(
        {
            "en": ["Hello", "Hello", "Goodbye"],
            "ur": ["سلام", "سلام", "خدا حافظ"],
        }
    )

    unique = remove_duplicate_pairs(dataset)

    assert len(unique) == 2


def test_seq2seq_returns_one_logit_per_target_position():
    encoder = Encoder(
        input_dim=20,
        embedding_dim=8,
        hidden_dim=16,
        num_layers=1,
        padding_idx=0,
    )
    decoder = Decoder(
        output_dim=20,
        embedding_dim=8,
        hidden_dim=16,
        num_layer=1,
        padding_idx=0,
    )
    model = Seq2Seq(encoder, decoder)
    source = torch.tensor([[2, 4, 5], [2, 4, 0]])
    target = torch.tensor([[2, 6, 7], [2, 8, 9]])

    logits = model(source, target, teacher_forcing_ratio=0.5)

    assert logits.shape == (2, 2, 20)