# Does Word Order Matter?

This CS6321 project compares three ways to supply token positions to a small Transformer for binary sentiment classification on IMDb reviews. The classifier uses one bidirectional encoder block and masked mean pooling. The variants use no position vectors, fixed sinusoidal vectors, or learned absolute position embeddings.

## Run the experiment

From the repository root, use Python 3.13 and `uv`. The first run downloads dependencies and the relevant split of the [pinned Stanford IMDb dataset](https://huggingface.co/datasets/stanfordnlp/imdb/tree/e6281661ce1c48d982bc483cf8a173c1bbeb5d31).

```sh
uv sync --locked
uv run --locked project/prepare.py --check
uv run --locked python -m project.experiment train --position-encoding none
uv run --locked python -m project.experiment train --position-encoding sinusoidal
uv run --locked python -m project.experiment train --position-encoding learned
uv run --locked python -m project.evaluate
```

The `seed` in `project/training_config.json` controls split generation and training. To generate review selections with the configured seed, run `uv run --locked project/prepare.py`. Training and evaluation use Apple MPS when available and CPU otherwise. All three commands share `project/training_config.json`. Outputs go to `project/runs/full-reviews/`, including training histories, selected checkpoints, `results.csv`, and per-review `predictions.csv`. For a new comparison, give all three training commands and evaluation the same fresh `--run-dir`.

## Data and controls

The published manifest uses seed 6321 to select 5,000 training reviews and 1,000 validation reviews from the official training split, plus 2,000 reviews from the official test split. Each subset is evenly balanced by label. The pipeline removes normalized duplicates, builds the vocabulary on training reviews, and preserves full review text after HTML removal and tokenization.

All variants use identical initial weights for shared layers and the same shuffled batches. Each run allows up to 20 epochs and stops after three epochs without improved validation macro-F1. The best validation checkpoint for each variant scores the same held-out test set.

## Original results

| Positional encoding | Selected epoch | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|
| None | 4 | 80.00% | 0.7992 |
| Sinusoidal | 5 | 79.60% | 0.7959 |
| Learned | 11 | 76.55% | 0.7647 |

The baseline led on this test subset. Sinusoidal encoding corrected 155 baseline errors and introduced 163, finishing eight reviews behind overall. These results come from one seed on Apple MPS. Retraining on different hardware can change the scores and selected epochs.

## Dataset citation

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). [Learning Word Vectors for Sentiment Analysis](https://aclanthology.org/P11-1015/). ACL-HLT 2011, pp. 142–150.
