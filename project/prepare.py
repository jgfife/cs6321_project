"""Build the reproducible IMDb review manifest for the word-order experiment."""

import argparse
import csv
import html
import io
import random
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import chain, islice
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

if __package__:
    from .settings import load_training_settings
else:
    from settings import load_training_settings


DATASET = "stanfordnlp/imdb"
REVISION = "e6281661ce1c48d982bc483cf8a173c1bbeb5d31"
MANIFEST = Path(__file__).with_name("splits.csv")
# Subset, official split, number per class. Training gets the first draw.
SUBSETS = (("train", "train", 2500), ("validation", "train", 500), ("test", "test", 1000))
LABELS = (0, 1)


def load_reviews(splits=("train", "test")):
    files = {
        split: hf_hub_download(
            repo_id=DATASET,
            repo_type="dataset",
            filename=f"plain_text/{split}-00000-of-00001.parquet",
            revision=REVISION,
        )
        for split in splits
    }
    return load_dataset("parquet", data_files=files)


def normalized_text(text):
    """Comparison key for duplicate checks. Keep punctuation and word order."""
    text = re.sub(r"</?[A-Za-z][^<>]*>", " ", text)
    text = unicodedata.normalize("NFKC", html.unescape(text)).casefold()
    return " ".join(text.split())


def select_reviews(reviews):
    rng = random.Random(load_training_settings()["seed"])
    reserves = {}
    for split in ("train", "test"):
        by_label = defaultdict(list)
        for index, label in enumerate(reviews[split]["label"]):
            by_label[label].append(index)
        for label in LABELS:
            indices = by_label[label]
            rng.shuffle(indices)
            reserves[split, label] = iter(indices)

    # Draw all initial cohorts before any refills can consume their IDs.
    draws = {}
    for subset, split, count in SUBSETS:
        for label in LABELS:
            pool = reserves[split, label]
            draws[subset, label] = list(islice(pool, count))

    seen_text = set()
    selected = []
    for subset, split, count in reversed(SUBSETS):
        for label in LABELS:
            pool = reserves[split, label]
            candidates = chain(draws[subset, label], pool)
            accepted = 0
            for index in candidates:
                key = normalized_text(reviews[split][index]["text"])
                if key in seen_text:
                    continue
                seen_text.add(key)
                selected.append((split, index, subset, label))
                accepted += 1
                if accepted == count:
                    break
            if accepted != count:
                raise ValueError(f"Only {accepted} unique reviews for {subset=} {label=}")
    return selected


def manifest_bytes(reviews):
    rows = select_reviews(reviews)
    counts = Counter((subset, label) for _, _, subset, label in rows)
    expected = {(subset, label): count for subset, _, count in SUBSETS for label in LABELS}
    if counts != expected or len({(split, index) for split, index, _, _ in rows}) != len(rows):
        raise ValueError("Manifest failed the class-count or unique-ID check")
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("official_split", "row_index", "subset", "label"))
    writer.writerows(sorted(rows))
    return output.getvalue().encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="rebuild and compare with splits.csv")
    args = parser.parse_args()
    content = manifest_bytes(load_reviews())
    if args.check:
        if not MANIFEST.exists() or content != MANIFEST.read_bytes():
            parser.exit(1, "Rebuilt manifest differs from the saved splits.csv or it is missing.\n")
        print("Rebuilt splits.csv is byte-identical.")
    else:
        MANIFEST.write_bytes(content)
        print(f"Wrote {MANIFEST}")


if __name__ == "__main__":
    main()
