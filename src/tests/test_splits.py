"""Check the exported train/test splits.

Generate the manifests first, then run from the repository root:

    python -m src.experiments.prepare_data
    python -m pytest src/tests
"""

import json

import pytest

from src.experiments.prepare_data import DATASETS, FOLDS, OUTPUT, SEEDS


FIXED = [name for name, spec in DATASETS.items() if spec.train_size is not None]
CROSS_VALIDATED = [name for name, spec in DATASETS.items() if spec.train_size is None]


def load_manifest(name):
    path = OUTPUT / f"{name}.json"
    assert path.is_file(), f"missing {path}; run prepare_data first"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", DATASETS)
def test_train_and_test_partition_the_samples(name):
    manifest = load_manifest(name)
    samples = DATASETS[name].shape[0]
    assert manifest["samples"] == samples
    assert manifest["splits"], "no splits exported"
    everything = list(range(samples))
    for number, split in enumerate(manifest["splits"]):
        assert split["train"] and split["test"], f"split {number} has an empty side"
        # Every index appears exactly once: no overlap, gap or duplicate.
        is_partition = sorted(split["train"] + split["test"]) == everything
        assert is_partition, f"split {number} is not a partition of the samples"


@pytest.mark.parametrize("name", FIXED)
def test_fixed_test_set_keeps_source_order(name):
    spec = DATASETS[name]
    splits = load_manifest(name)["splits"]
    assert [split["seed"] for split in splits] == list(SEEDS)
    train = list(range(spec.train_size))
    test = list(range(spec.train_size, spec.shape[0]))
    for split in splits:
        unchanged = split["train"] == train and split["test"] == test
        assert unchanged, f"seed {split['seed']}: train or test set changed"


@pytest.mark.parametrize("name", CROSS_VALIDATED)
def test_cross_validation_tests_each_sample_once_per_repetition(name):
    splits = load_manifest(name)["splits"]
    expected = [(seed, fold) for seed in SEEDS[:10] for fold in range(FOLDS)]
    assert [(split["seed"], split["fold"]) for split in splits] == expected
    everything = list(range(DATASETS[name].shape[0]))
    for seed in SEEDS[:10]:
        tested = [i for split in splits if split["seed"] == seed for i in split["test"]]
        once = sorted(tested) == everything
        assert once, f"seed {seed}: samples not tested exactly once"
