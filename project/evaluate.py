"""Evaluate the three selected checkpoints on the reserved IMDb reviews."""

import argparse
import csv
import io
import json
import math
import tempfile
from collections import Counter
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score

from .config import RUN_MANIFEST, RUN_VOCABULARY
from .data import PAD_ID, UNK_ID, EncodedReview, ReviewBatch, encode_tokens, make_loader, tokenize
from .experiment import DEFAULT_RUN_DIR, select_device
from .model import POSITION_CAPACITY, POSITION_ENCODINGS, SentimentClassifier
from .prepare import DATASET, LABELS, REVISION, SUBSETS, load_reviews


PREDICTION_FIELDS = ("official_split", "row_index", "label", *POSITION_ENCODINGS)
RESULT_FIELDS = ("position_encoding", "selected_epoch", "test_accuracy", "test_macro_f1")


def load_shared_inputs(run_dir: Path) -> tuple[dict, str, bytes, dict[str, int]]:
    """Verify the shared training snapshot before loading the official test set."""
    shared = run_dir / "shared"
    config_bytes = (shared / "config.json").read_bytes()
    config = json.loads(config_bytes)
    dataset, vocabulary = config["dataset"], config["vocabulary"]
    if (
        config["format_version"] != 1
        or config["input"] != {"policy": "full_reviews", "max_tokens": None, "right_pad_to_batch_max": True}
        or config["architecture"]["position_capacity"] != POSITION_CAPACITY
    ):
        raise ValueError("Expected the supported full-review training configuration.")
    if (dataset["id"], dataset["revision"], dataset["manifest"]) != (DATASET, REVISION, RUN_MANIFEST):
        raise ValueError("Shared configuration does not identify the pinned IMDb manifest.")
    if (vocabulary["path"], vocabulary["built_from"], vocabulary["pad_id"], vocabulary["unknown_id"]) != (
        RUN_VOCABULARY, "train", PAD_ID, UNK_ID
    ):
        raise ValueError("Shared configuration does not identify the frozen training vocabulary.")

    manifest_bytes = (shared / RUN_MANIFEST).read_bytes()
    vocab_bytes = (shared / RUN_VOCABULARY).read_bytes()
    if sha256(manifest_bytes).hexdigest() != dataset["manifest_sha256"]:
        raise ValueError("Shared manifest hash does not match the training configuration.")
    if sha256(vocab_bytes).hexdigest() != vocabulary["sha256"]:
        raise ValueError("Shared vocabulary hash does not match the training configuration.")
    vocab = json.loads(vocab_bytes)
    if (
        len(vocab) != config["model_kwargs"]["vocab_size"]
        or vocab.get("<pad>") != PAD_ID
        or vocab.get("<unk>") != UNK_ID
        or any(type(index) is not int for index in vocab.values())
        or set(vocab.values()) != set(range(len(vocab)))
    ):
        raise ValueError("Shared vocabulary IDs do not match the model's vocabulary.")
    return config, sha256(config_bytes).hexdigest(), manifest_bytes, vocab


def load_test_reviews(manifest_bytes: bytes, vocab: dict[str, int]) -> list[EncodedReview]:
    expected_count = next(count for subset, _, count in SUBSETS if subset == "test")
    selected = {}
    for row in csv.DictReader(io.StringIO(manifest_bytes.decode("utf-8"), newline="")):
        if row["subset"] != "test":
            continue
        index, label = int(row["row_index"]), int(row["label"])
        if row["official_split"] != "test" or index < 0 or label not in LABELS:
            raise ValueError(f"Invalid official test row in manifest: {row}")
        if index in selected:
            raise ValueError(f"Repeated official test row in manifest: {index}")
        selected[index] = label
    if Counter(selected.values()) != dict.fromkeys(LABELS, expected_count):
        raise ValueError(f"Expected {expected_count} reserved test reviews per label.")

    official_test = load_reviews(("test",))["test"]
    encoded = []
    for index, label in sorted(selected.items()):
        if index >= len(official_test):
            raise ValueError(f"Invalid official test row index: {index}.")
        review = official_test[index]
        if review["label"] != label:
            raise ValueError(f"Label mismatch for official test row {index}.")
        token_ids = encode_tokens(tokenize(review["text"]), vocab)
        if len(token_ids) > POSITION_CAPACITY:
            raise ValueError(f"Official test row {index} exceeds the position table capacity.")
        encoded.append(EncodedReview(index, token_ids, label))
    return encoded


def load_selected_model(
    run_dir: Path, encoding: str, config: dict, config_hash: str
) -> tuple[int, SentimentClassifier]:
    variant = run_dir / encoding
    summary = json.loads((variant / "summary.json").read_bytes())
    history = [json.loads(line) for line in (variant / "history.jsonl").read_text().splitlines()]
    if (
        not history
        or [entry["epoch"] for entry in history] != list(range(1, len(history) + 1))
        or not all(math.isfinite(entry["validation_macro_f1"]) for entry in history)
    ):
        raise ValueError(f"Invalid validation history for {encoding}.")
    selected = max(history, key=lambda entry: entry["validation_macro_f1"])
    epoch, score = selected["epoch"], selected["validation_macro_f1"]
    if (
        summary["position_encoding"], summary["config_sha256"], summary["checkpoint"],
        summary["selected_epoch"], summary["best_validation_macro_f1"], summary["stopping_epoch"],
    ) != (encoding, config_hash, "best.pt", epoch, score, len(history)):
        raise ValueError(f"Training summary does not match the shared configuration and history for {encoding}.")

    checkpoint = torch.load(variant / "best.pt", map_location="cpu", weights_only=True)
    model_kwargs = dict(config["model_kwargs"], position_encoding=encoding)
    if (
        checkpoint["config_sha256"], checkpoint["model_kwargs"],
        checkpoint["epoch"], checkpoint["validation_macro_f1"],
    ) != (config_hash, model_kwargs, epoch, score):
        raise ValueError(f"Selected checkpoint does not match the training artifacts for {encoding}.")
    model = SentimentClassifier(**model_kwargs)
    model.load_state_dict(checkpoint["model_state_dict"])
    return epoch, model


@torch.inference_mode()
def predict(
    model: SentimentClassifier,
    batches: Iterable[ReviewBatch],
    labels: dict[int, int],
    *,
    device: torch.device,
) -> dict[int, int]:
    """Score each reserved ID exactly once and verify its label at batching time."""
    model.eval()
    predictions = {}
    finite = torch.ones((), dtype=torch.bool, device=device)
    for batch in batches:
        logits = model(batch.token_ids.to(device), batch.padding_mask.to(device))
        finite &= logits.isfinite().all()
        predicted = logits.argmax(dim=1).cpu().tolist()
        for index, label, prediction in zip(
            batch.row_indices.tolist(), batch.labels.tolist(), predicted, strict=True
        ):
            if index in predictions or labels.get(index) != label:
                raise ValueError(f"Unexpected, repeated, or mislabeled test row: {index}.")
            predictions[index] = prediction
    if predictions.keys() != labels.keys():
        raise ValueError("Predictions do not cover every reserved test row.")
    if not finite.item():
        raise ValueError("Non-finite logits on the test split.")
    return predictions


def evaluate(run_dir: Path) -> None:
    config, config_hash, manifest_bytes, vocab = load_shared_inputs(run_dir)
    models = {
        encoding: load_selected_model(run_dir, encoding, config, config_hash)
        for encoding in POSITION_ENCODINGS
    }
    reviews = load_test_reviews(manifest_bytes, vocab)
    labels = {review.row_index: review.label for review in reviews}
    loader = make_loader(reviews, batch_size=config["batch_size"], seed=config["seed"])
    device = select_device()

    predictions = {}
    for encoding, (_, model) in models.items():
        print(f"Evaluating {encoding} on {device} with {len(labels)} reserved reviews.", flush=True)
        predictions[encoding] = predict(model.to(device), loader, labels, device=device)
        model.cpu()

    rows = [
        ("test", index, label, *(predictions[encoding][index] for encoding in POSITION_ENCODINGS))
        for index, label in labels.items()
    ]
    true_labels = [row[2] for row in rows]
    results = []
    for column, encoding in enumerate(POSITION_ENCODINGS, start=3):
        predicted_labels = [row[column] for row in rows]
        accuracy = accuracy_score(true_labels, predicted_labels)
        macro_f1 = f1_score(true_labels, predicted_labels, labels=LABELS, average="macro", zero_division=0)
        results.append((encoding, models[encoding][0], accuracy, macro_f1))

    with tempfile.TemporaryDirectory(prefix=".evaluation-", dir=run_dir) as temporary:
        outputs = (("predictions.csv", PREDICTION_FIELDS, rows), ("results.csv", RESULT_FIELDS, results))
        for name, fields, records in outputs:
            with (Path(temporary) / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(fields)
                writer.writerows(records)
        for name, _, _ in outputs:
            (Path(temporary) / name).replace(run_dir / name)
    print(f"Wrote predictions.csv and results.csv to {run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, default=DEFAULT_RUN_DIR, help="trained comparison directory"
    )
    evaluate(parser.parse_args().run_dir)


if __name__ == "__main__":
    main()
