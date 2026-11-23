"""Validate datasets and export the shared evaluation protocol."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import os
import platform
from random import Random

from src.data.datasets import CACHE, DATASETS, load_dataset


ROUNDS = 100
FOLDS = 10
SEEDS = tuple(range(24127231, 24127251))
OUTPUT = Path(__file__).resolve().parent / "output"


def evaluation_splits(name, labels):
    """Yield zero-based train/test indices and the seed for each trial."""
    train_size = DATASETS[name].train_size
    if train_size is not None:
        train = list(range(train_size))
        test = list(range(train_size, len(labels)))
        for seed in SEEDS:
            yield {"seed": seed, "train": train, "test": test}
        return

    by_class = defaultdict(list)
    for index, label in enumerate(labels):
        by_class[label].append(index)
    all_indices = set(range(len(labels)))
    for seed in SEEDS[:10]:
        random = Random(seed)
        folds = [[] for _ in range(FOLDS)]
        offset = 0
        for label in sorted(by_class):
            shuffled = by_class[label].copy()
            random.shuffle(shuffled)
            for index, row in enumerate(shuffled, start=offset):
                folds[index % FOLDS].append(row)
            offset += len(shuffled)
        for fold, test in enumerate(folds):
            yield {
                "seed": seed,
                "fold": fold,
                "train": sorted(all_indices.difference(test)),
                "test": sorted(test),
            }


def prepare(name, cache_dir, output):
    spec = DATASETS[name]
    data = load_dataset(name, cache_dir)
    labels = Counter(data.y)
    manifest = {
        "dataset": name,
        "scope": "extension" if name == "waveform" else "replication",
        "source": spec.source,
        "source_files": spec.files,
        "source_sha256": data.source_sha256,
        "samples": len(data.X),
        "features": spec.shape[1],
        "categorical_columns": data.categorical,
        "class_counts": dict(sorted(labels.items())),
        "missing_by_column": [sum(value is None for value in col) for col in zip(*data.X)],
        "evaluation": "fixed_test" if spec.train_size is not None else "repeated_stratified_cv",
        "rounds": ROUNDS,
        "metric": "mean_test_error_percent",
        "splits": list(evaluation_splits(name, data.y)),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{name}.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    print(f"{name}: {len(data.X)} rows, {spec.shape[1]} features, {len(labels)} classes, "
          f"{sum(manifest['missing_by_column'])} missing cells, {len(manifest['splits'])} trials")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", metavar="DATASET", help="Defaults to all 13 datasets.")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    unknown = set(args.datasets).difference(DATASETS)
    if unknown:
        parser.error(f"unknown dataset(s): {', '.join(sorted(unknown))}")

    for name in args.datasets or DATASETS:
        prepare(name, args.cache, args.output)
    environment = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "architecture": platform.machine(),
        "processor": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or None,
        "logical_cpus": os.cpu_count(),
        "dependencies": {},
    }
    (args.output / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
