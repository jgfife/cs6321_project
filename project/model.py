"""A bidirectional Transformer for binary IMDb sentiment classification."""

import math

import torch
from torch import Tensor, nn

from .data import PAD_ID


POSITION_ENCODINGS = ("none", "sinusoidal", "learned")
POSITION_CAPACITY = 4096


def _sinusoidal_table(width: int, *, device: torch.device) -> Tensor:
    positions = torch.arange(POSITION_CAPACITY, dtype=torch.float32, device=device)
    channels = torch.arange(0, width, 2, dtype=torch.float32, device=device)
    frequencies = torch.exp(channels * (-math.log(10_000) / width))
    angles = positions[:, None] * frequencies
    table = torch.empty((POSITION_CAPACITY, width), dtype=angles.dtype, device=device)
    table[:, 0::2] = angles.sin()
    table[:, 1::2] = angles[:, : width // 2].cos()
    return table


class SentimentClassifier(nn.Module):
    """Classify reviews using one encoder block and an optional position signal."""

    def __init__(
        self,
        vocab_size: int,
        *,
        width: int = 64,
        num_heads: int = 4,
        dropout: float = 0.1,
        position_encoding: str = "none",
    ):
        super().__init__()
        if position_encoding not in POSITION_ENCODINGS:
            raise ValueError(f"position_encoding must be one of {POSITION_ENCODINGS}")
        self.position_encoding = position_encoding

        # Initialize shared layers before any mode-specific parameters.
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=PAD_ID)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=num_heads,
            dim_feedforward=4 * width,
            dropout=dropout,
            batch_first=True,
        )
        self.classifier = nn.Linear(width, 2)

        if position_encoding == "sinusoidal":
            self.register_buffer(
                "sinusoidal_positions",
                _sinusoidal_table(width, device=self.embedding.weight.device),
                persistent=False,
            )
        elif position_encoding == "learned":
            self.learned_positions = nn.Embedding(POSITION_CAPACITY, width)

    def forward(self, token_ids: Tensor, padding_mask: Tensor) -> Tensor:
        """Return two logits per review. Each review has at least one real token."""
        length = token_ids.size(1)
        if self.position_encoding != "none" and length > POSITION_CAPACITY:
            raise ValueError(
                f"Input has {length} positions, exceeding the position table capacity of "
                f"{POSITION_CAPACITY}."
            )

        inputs = self.embedding(token_ids)
        if self.position_encoding == "sinusoidal":
            inputs = inputs + self.sinusoidal_positions[:length].to(dtype=inputs.dtype)
        elif self.position_encoding == "learned":
            position_ids = torch.arange(length, device=inputs.device)
            inputs = inputs + self.learned_positions(position_ids)

        encoded = self.encoder(inputs, src_key_padding_mask=padding_mask)
        real_token_count = (~padding_mask).sum(dim=1, keepdim=True)
        pooled = encoded.masked_fill(padding_mask.unsqueeze(-1), 0).sum(dim=1) / real_token_count
        return self.classifier(pooled)
