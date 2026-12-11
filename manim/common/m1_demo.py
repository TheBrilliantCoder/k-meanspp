"""Deterministic decision-stump example for the AdaBoost.M1 animation."""

from dataclasses import dataclass

import numpy as np


DEMO_SEED = 24127231


@dataclass(frozen=True)
class DecisionStump:
    axis: int
    threshold: float
    low_label: int

    def predict(self, points: np.ndarray) -> np.ndarray:
        return np.where(points[:, self.axis] <= self.threshold, self.low_label, -self.low_label)


@dataclass(frozen=True)
class BoostingRound:
    stump: DecisionStump
    weights: np.ndarray
    incorrect: np.ndarray
    epsilon: float
    beta: float
    vote_weight: float
    next_weights: np.ndarray


def make_demo_data() -> tuple[np.ndarray, np.ndarray]:
    """Return two classes with a corner-shaped boundary and seeded jitter."""
    grid_x, grid_y = np.meshgrid(np.arange(4) - 1.5, np.arange(3) - 1.0)
    grid = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    labels = np.where((grid[:, 0] > -1) & (grid[:, 1] > -0.5), 1, -1)
    rng = np.random.default_rng(DEMO_SEED)
    return grid + rng.uniform(-0.12, 0.12, grid.shape), labels


def run_demo(points: np.ndarray, labels: np.ndarray, rounds: int = 3) -> tuple[BoostingRound, ...]:
    """Fit axis-aligned stumps and record the values used in each animation beat."""
    stumps = []
    for axis in range(points.shape[1]):
        coordinates = np.unique(points[:, axis])
        thresholds = (coordinates[:-1] + coordinates[1:]) / 2
        for threshold in thresholds:
            for low_label in (-1, 1):
                stumps.append(DecisionStump(axis, float(threshold), low_label))

    candidates = np.array([stump.predict(points) != labels for stump in stumps])
    weights = np.full(len(labels), 1 / len(labels))
    trace = []
    for _ in range(rounds):
        errors = candidates @ weights
        # Treat floating-point ties as ties and keep the first candidate.
        best_index = int(np.flatnonzero(np.isclose(errors, errors.min(), rtol=0, atol=1e-12))[0])
        incorrect = candidates[best_index]
        epsilon = float(errors[best_index])
        if epsilon <= 0 or epsilon >= 0.5:
            raise ValueError("The demo requires each stump's weighted error to be between 0 and 1/2.")

        beta = epsilon / (1 - epsilon)
        vote_weight = float(np.log(1 / beta))
        next_weights = weights * np.where(incorrect, 1.0, beta)
        next_weights /= next_weights.sum()
        trace.append(
            BoostingRound(stumps[best_index], weights, incorrect, epsilon, beta, vote_weight, next_weights)
        )
        weights = next_weights
    return tuple(trace)


def ensemble_scores(points: np.ndarray, trace: tuple[BoostingRound, ...]) -> np.ndarray:
    """Return the +1 vote total minus the -1 vote total at each point."""
    scores = np.zeros(len(points))
    for round_ in trace:
        scores += round_.vote_weight * round_.stump.predict(points)
    return scores
