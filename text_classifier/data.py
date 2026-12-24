"""Shared dataset loading and deterministic sample selection."""

from datasets import Dataset, DatasetDict, load_dataset


DATASET_NAME = "stanfordnlp/imdb"


def load_imdb(
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
    seed: int = 42,
) -> DatasetDict:
    """Load IMDb and optionally select reproducible subsets of each split."""
    dataset = load_dataset(DATASET_NAME)
    limits = {
        "train": max_train_samples,
        "test": max_test_samples,
    }

    selected = {}
    for split, limit in limits.items():
        rows: Dataset = dataset[split]
        if limit is not None:
            if limit < 1:
                raise ValueError(f"{split} sample limit must be greater than zero")
            rows = rows.shuffle(seed=seed).select(range(min(limit, len(rows))))
        selected[split] = rows

    return DatasetDict(selected)
