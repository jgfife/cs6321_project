"""Train the IMDb sentiment classifier or run a one-batch smoke check."""

import argparse
import errno
import json
import math
import os
import platform
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable
from hashlib import sha256
from itertools import islice
from pathlib import Path
from typing import BinaryIO, NamedTuple

import torch
from sklearn.metrics import f1_score
from torch.nn.functional import cross_entropy

from .config import RUN_MANIFEST, RUN_VOCABULARY, effective_config
from .data import EncodedReview, ReviewBatch, load_train_validation, make_loader
from .model import POSITION_ENCODINGS, SentimentClassifier
from .prepare import LABELS, MANIFEST, SUBSETS
from .settings import TRAINING_CONFIG, load_training_settings


DEFAULT_RUN_DIR = Path(__file__).with_name("runs") / "full-reviews"


class TrainingStats(NamedTuple):
    mean_loss: float
    batches: int
    reviews: int


def select_device() -> torch.device:
    """Use Apple's MPS backend when PyTorch can access it."""
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def train_epoch(
    model: SentimentClassifier,
    batches: Iterable[ReviewBatch],
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    max_batches: int | None = None,
) -> TrainingStats:
    """Update a model already on device and return the mean loss per review."""
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be positive")

    model.train()
    total_loss = torch.zeros((), device=device)
    batch_count = 0
    review_count = 0
    for batch in islice(batches, max_batches):
        labels = batch.labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch.token_ids.to(device), batch.padding_mask.to(device))
        loss = cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.detach() * batch_size
        batch_count += 1
        review_count += batch_size

    if review_count == 0:
        raise ValueError("Training requires at least one review")
    return TrainingStats(total_loss.item() / review_count, batch_count, review_count)


@torch.inference_mode()
def validation_macro_f1(
    model: SentimentClassifier, batches: Iterable[ReviewBatch], *, device: torch.device
) -> float:
    """Compute one macro-F1 on the entire validation split."""
    model.eval()
    labels = []
    predictions = []
    finite_logits = torch.ones((), dtype=torch.bool, device=device)
    for batch in batches:
        logits = model(batch.token_ids.to(device), batch.padding_mask.to(device))
        finite_logits &= logits.isfinite().all()
        predictions.append(logits.argmax(dim=1))
        labels.extend(batch.labels.tolist())
    if not labels:
        raise ValueError("Validation requires at least one review")
    if not finite_logits.item():
        raise ValueError("Non-finite logits on the validation split")
    predicted_labels = torch.cat(predictions).cpu().tolist()
    return float(f1_score(labels, predicted_labels, labels=LABELS, average="macro", zero_division=0))


def _json_bytes(record: dict, *, indent: int | None = None) -> bytes:
    return (json.dumps(record, indent=indent, sort_keys=True, allow_nan=False) + "\n").encode()


def _write_atomic(path: Path, write: Callable[[BinaryIO], object]) -> None:
    """Publish a complete file without destroying the previous version on interruption."""
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("wb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _publish_shared(staged: Path, shared: Path) -> None:
    """Publish the whole input bundle at once or verify an existing bundle."""
    try:
        staged.rename(shared)
    except OSError as error:
        if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
            raise
        for artifact in staged.iterdir():
            existing = shared / artifact.name
            if not existing.is_file() or existing.read_bytes() != artifact.read_bytes():
                raise ValueError(f"Shared training inputs differ at {existing}. Use a new --run-dir.") from error


def _prepare_shared_inputs(
    run_dir: Path, manifest: Path, settings: dict
) -> tuple[dict, str, list[EncodedReview], list[EncodedReview]]:
    """Encode the development cohorts and verify or publish their shared configuration."""
    run_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".shared-", dir=run_dir) as directory:
        staged = Path(directory) / "shared"
        staged.mkdir()
        manifest_bytes = manifest.read_bytes()
        snapshot = staged / RUN_MANIFEST
        snapshot.write_bytes(manifest_bytes)
        vocab, train, validation = load_train_validation(snapshot)
        vocabulary_bytes = _json_bytes(vocab)
        (staged / RUN_VOCABULARY).write_bytes(vocabulary_bytes)

        counts = {
            "train": dict(Counter(review.label for review in train)),
            "validation": dict(Counter(review.label for review in validation)),
        }
        for subset, _, count in SUBSETS:
            if subset in counts and counts[subset] != dict.fromkeys(LABELS, count):
                raise ValueError(f"Expected {count} saved {subset} reviews per class, found {counts[subset]}.")

        config = effective_config(
            settings,
            vocab_size=len(vocab),
            manifest_sha256=sha256(manifest_bytes).hexdigest(),
            vocabulary_sha256=sha256(vocabulary_bytes).hexdigest(),
            counts_by_label=counts,
        )
        config_bytes = _json_bytes(config, indent=2)
        (staged / "config.json").write_bytes(config_bytes)
        _publish_shared(staged, run_dir / "shared")
    return config, sha256(config_bytes).hexdigest(), train, validation


def train_variant(
    position_encoding: str, run_dir: Path, *, manifest: Path = MANIFEST
) -> dict:
    """Train one variant from scratch using a shared, immutable comparison configuration."""
    if position_encoding not in POSITION_ENCODINGS:
        raise ValueError(f"position_encoding must be one of {POSITION_ENCODINGS}")
    variant_dir = run_dir / position_encoding
    if variant_dir.exists():
        raise FileExistsError(f"Training output already exists at {variant_dir}. Use a new --run-dir.")

    settings = load_training_settings(TRAINING_CONFIG)
    config, config_hash, train, validation = _prepare_shared_inputs(run_dir, manifest, settings)

    # Only one invocation can claim a variant, including concurrent launches.
    variant_dir.mkdir()
    device = select_device()
    runtime = {
        "device": str(device),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
    }
    seed = config["seed"]
    torch.manual_seed(seed)
    model_kwargs = dict(config["model_kwargs"], position_encoding=position_encoding)
    model = SentimentClassifier(**model_kwargs).to(device)
    # Building the learned position table consumes random draws on CPU.
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), **config["optimizer"]["kwargs"])
    train_loader = make_loader(train, batch_size=config["batch_size"], shuffle=True, seed=seed)
    validation_loader = make_loader(validation, batch_size=config["batch_size"], seed=seed)

    history = []
    best_epoch = 0
    best_score = -math.inf
    stop_reason = "epoch_cap"
    print(f"Training {position_encoding} on {device}. Writing to {variant_dir}", flush=True)
    for epoch in range(1, config["max_epochs"] + 1):
        stats = train_epoch(model, train_loader, optimizer, device=device)
        if not math.isfinite(stats.mean_loss):
            raise ValueError(f"Non-finite training loss at epoch {epoch}: {stats.mean_loss}")
        score = validation_macro_f1(model, validation_loader, device=device)
        if score > best_score:
            best_epoch, best_score = epoch, score
            checkpoint = {
                "epoch": best_epoch,
                "validation_macro_f1": best_score,
                "model_kwargs": model_kwargs,
                "model_state_dict": model.state_dict(),
                "config_sha256": config_hash,
                "runtime": runtime,
            }
            _write_atomic(variant_dir / "best.pt", lambda stream: torch.save(checkpoint, stream))

        record = {"epoch": epoch, "train_loss": stats.mean_loss, "validation_macro_f1": score}
        history.append(_json_bytes(record))
        _write_atomic(variant_dir / "history.jsonl", lambda stream: stream.writelines(history))
        print(
            f"Epoch {epoch:2d} | train loss {stats.mean_loss:.6f} | validation macro-F1 {score:.8f}",
            flush=True,
        )
        if epoch - best_epoch >= config["patience"]:
            stop_reason = "patience"
            break

    summary = {
        "position_encoding": position_encoding,
        "selected_epoch": best_epoch,
        "best_validation_macro_f1": best_score,
        "stopping_epoch": epoch,
        "stop_reason": stop_reason,
        "checkpoint": "best.pt",
        "config_sha256": config_hash,
        "runtime": runtime,
    }
    _write_atomic(variant_dir / "summary.json", lambda stream: stream.write(_json_bytes(summary, indent=2)))
    print(f"Selected epoch {best_epoch}. Stopped at epoch {epoch} ({stop_reason}).", flush=True)
    return summary


def _smoke(position_encoding: str) -> None:
    seed = load_training_settings(TRAINING_CONFIG)["seed"]
    vocab, train, _ = load_train_validation()
    torch.manual_seed(seed)
    device = select_device()
    model = SentimentClassifier(len(vocab), position_encoding=position_encoding).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loader = make_loader(train, batch_size=4, shuffle=True, seed=seed)
    stats = train_epoch(model, loader, optimizer, device=device, max_batches=1)
    if not math.isfinite(stats.mean_loss):
        raise ValueError(f"Non-finite smoke-check loss: {stats.mean_loss}")
    print(
        f"Trained on {stats.reviews} IMDb reviews in {stats.batches} batch on {device}. "
        f"Position encoding: {position_encoding}. Loss: {stats.mean_loss:.6f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "train"))
    parser.add_argument("--position-encoding", choices=POSITION_ENCODINGS, default="none")
    parser.add_argument(
        "--run-dir", type=Path, default=DEFAULT_RUN_DIR, help="comparison output directory for train"
    )
    args = parser.parse_args()

    if args.command == "smoke":
        _smoke(args.position_encoding)
    else:
        train_variant(args.position_encoding, args.run_dir)


if __name__ == "__main__":
    main()
