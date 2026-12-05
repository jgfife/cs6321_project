"""Build the comparison snapshot from the training settings and inputs."""

from .data import PAD_ID, UNK_ID
from .model import POSITION_CAPACITY
from .prepare import DATASET, LABELS, REVISION
from .settings import TRAINING_CONFIG as TRAINING_CONFIG
from .settings import load_training_settings as load_training_settings


RUN_MANIFEST = "splits.csv"
RUN_VOCABULARY = "vocabulary.json"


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
