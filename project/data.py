"""Tokenize the saved IMDb development reviews and batch them for PyTorch."""

import csv
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import torch
from bs4 import BeautifulSoup
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from .prepare import MANIFEST, load_reviews
from .settings import load_training_settings


PAD_ID = 0
UNK_ID = 1
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:'[^\W_]+)*|[^\s]")


class EncodedReview(NamedTuple):
    row_index: int
    token_ids: list[int]
    label: int


class ReviewBatch(NamedTuple):
    token_ids: torch.Tensor
    padding_mask: torch.Tensor
    labels: torch.Tensor
    row_indices: torch.Tensor


def tokenize(text: str) -> list[str]:
    """Extract ordered words, contractions, punctuation, and symbols."""
    text = BeautifulSoup(text, "html.parser").get_text(separator=" ")
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return TOKEN_PATTERN.findall(text)


def build_vocab(training_tokens: Iterable[Sequence[str]]) -> dict[str, int]:
    """Assign stable IDs to tokens observed in training."""
    vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID}
    tokens = {token for review in training_tokens for token in review} - vocab.keys()
    vocab.update((token, index) for index, token in enumerate(sorted(tokens), start=len(vocab)))
    return vocab


def encode_tokens(tokens: Iterable[str], vocab: Mapping[str, int]) -> list[int]:
    """Apply the training vocabulary and give empty reviews one unknown token."""
    return [vocab.get(token, UNK_ID) for token in tokens] or [UNK_ID]


def load_train_validation(
    manifest: Path = MANIFEST,
) -> tuple[dict[str, int], list[EncodedReview], list[EncodedReview]]:
    """Return the training vocabulary and encoded train and validation lists."""
    reviews = load_reviews(("train",))["train"]
    tokenized = {"train": [], "validation": []}
    seen_indices = set()
    with manifest.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            subset = row["subset"]
            if subset not in tokenized:
                continue
            index = int(row["row_index"])
            label = int(row["label"])
            if row["official_split"] != "train" or not 0 <= index < len(reviews):
                raise ValueError(f"Invalid official train row in manifest: {row}")
            if index in seen_indices:
                raise ValueError(f"Repeated official train row in manifest: {index}")
            review = reviews[index]
            if review["label"] != label:
                raise ValueError(f"Label mismatch for official train row {index}")
            tokenized[subset].append((index, tokenize(review["text"]), label))
            seen_indices.add(index)

    vocab = build_vocab(tokens for _, tokens, _ in tokenized["train"])
    encoded = {
        subset: [
            EncodedReview(index, encode_tokens(tokens, vocab), label)
            for index, tokens, label in rows
        ]
        for subset, rows in tokenized.items()
    }
    return vocab, encoded["train"], encoded["validation"]


def collate_reviews(reviews: Sequence[EncodedReview]) -> ReviewBatch:
    """Right-pad to the longest review in the batch. True masks padding."""
    token_ids = pad_sequence(
        [torch.tensor(review.token_ids, dtype=torch.long) for review in reviews],
        batch_first=True,
        padding_value=PAD_ID,
    )
    return ReviewBatch(
        token_ids=token_ids,
        padding_mask=token_ids.eq(PAD_ID),
        labels=torch.tensor([review.label for review in reviews], dtype=torch.long),
        row_indices=torch.tensor([review.row_index for review in reviews], dtype=torch.long),
    )


def make_loader(
    reviews: Sequence[EncodedReview],
    *,
    batch_size: int,
    shuffle: bool = False,
    seed: int | None = None,
) -> DataLoader:
    if seed is None:
        seed = load_training_settings()["seed"]
    return DataLoader(
        reviews,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_reviews,
        generator=torch.Generator().manual_seed(seed),
    )


def main():
    vocab, train, validation = load_train_validation()
    print(f"Vocabulary size including reserved IDs: {len(vocab):,}")
    for subset, reviews in (("train", train), ("validation", validation)):
        batch = next(iter(make_loader(reviews, batch_size=32, shuffle=subset == "train")))
        print(f"{subset}: {len(reviews):,} reviews, first batch shape {tuple(batch.token_ids.shape)}")


if __name__ == "__main__":
    main()
