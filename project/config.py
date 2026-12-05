"""Load editable training settings and build the comparison snapshot."""

import json
import math
from pathlib import Path

from .data import PAD_ID, UNK_ID
from .model import POSITION_CAPACITY
from .prepare import DATASET, LABELS, REVISION


TRAINING_CONFIG = Path(__file__).with_name("training_config.json")
RUN_MANIFEST = "splits.csv"
RUN_VOCABULARY = "vocabulary.json"


def _require_keys(settings: object, expected: set[str], section: str) -> None:
    if not isinstance(settings, dict) or settings.keys() != expected:
        raise ValueError(f"{section} must contain exactly these keys: {', '.join(sorted(expected))}.")


def _is_finite_number(value: object) -> bool:
    return type(value) in (float, int) and -math.inf < value < math.inf


def load_training_settings(path: Path) -> dict:
    settings = json.loads(path.read_text(encoding="utf-8"))
    _require_keys(settings, {"seed", "batch_size", "model", "adamw", "max_epochs", "patience"}, path.name)
    model = settings["model"]
    _require_keys(model, {"width", "num_heads", "dropout"}, f"{path.name} model")
    adamw = settings["adamw"]
    _require_keys(adamw, {"lr", "betas", "eps", "weight_decay"}, f"{path.name} adamw")

    seed = settings["seed"]
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError(f"{path.name} seed must be a nonnegative 64-bit integer.")
    for key in ("batch_size", "max_epochs", "patience"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{path.name} {key} must be a positive integer.")
    width, heads = model["width"], model["num_heads"]
    if type(width) is not int or type(heads) is not int or min(width, heads) < 1 or width % heads:
        raise ValueError(
            f"{path.name} width and num_heads must be positive integers, with width divisible by num_heads."
        )
    dropout = model["dropout"]
    if not _is_finite_number(dropout) or not 0 <= dropout <= 1:
        raise ValueError(f"{path.name} dropout must be between 0 and 1.")

    betas = adamw["betas"]
    if not isinstance(betas, list) or len(betas) != 2 or not all(
        _is_finite_number(beta) and 0 <= beta < 1 for beta in betas
    ):
        raise ValueError(f"{path.name} adamw betas must contain two numbers in [0, 1).")
    for key in ("lr", "eps", "weight_decay"):
        value = adamw[key]
        if not _is_finite_number(value) or value < 0:
            raise ValueError(f"{path.name} adamw {key} must be a finite, nonnegative number.")
    return settings


def effective_config(
    settings: dict,
    *,
    vocab_size: int,
    manifest_sha256: str,
    vocabulary_sha256: str,
    counts_by_label: dict[str, dict[int, int]],
) -> dict:
    """Bind the full-run settings to the saved inputs and fixed experiment policies."""
    return {
        "format_version": 1,
        "dataset": {
            "id": DATASET,
            "revision": REVISION,
            "manifest": RUN_MANIFEST,
            "manifest_sha256": manifest_sha256,
            "counts_by_label": counts_by_label,
        },
        "vocabulary": {
            "path": RUN_VOCABULARY,
            "sha256": vocabulary_sha256,
            "built_from": "train",
            "pad_id": PAD_ID,
            "unknown_id": UNK_ID,
        },
        "input": {"policy": "full_reviews", "max_tokens": None, "right_pad_to_batch_max": True},
        "model_kwargs": dict(settings["model"], vocab_size=vocab_size),
        "architecture": {
            "encoder_layers": 1,
            "feedforward_width": 4 * settings["model"]["width"],
            "position_capacity": POSITION_CAPACITY,
            "output_logits": len(LABELS),
        },
        "seed": settings["seed"],
        "batch_size": settings["batch_size"],
        "optimizer": {"name": "AdamW", "kwargs": settings["adamw"]},
        "loss": "cross_entropy",
        "validation_metric": {"name": "macro_f1", "labels": LABELS, "zero_division": 0},
        "max_epochs": settings["max_epochs"],
        "patience": settings["patience"],
    }
