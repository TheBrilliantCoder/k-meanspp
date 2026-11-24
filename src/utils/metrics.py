"""Evaluation metrics for comparing replicated experiments against Freund & Schapire (1996)."""

from __future__ import annotations

import numpy as np


def error_rate_percent(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Classification error rate in percent [0, 100]."""
    return float(np.mean(y_true != y_pred) * 100.0)


def relative_deviation_percent(ours: float, paper: float) -> float:
    """Relative deviation (%) of replicated error rate vs paper error rate: (ours - paper) / paper * 100."""
    if paper == 0.0:
        return 0.0 if ours == 0.0 else float("inf")
    return (ours - paper) / paper * 100.0


def relative_improvement_percent(base_err: float, ensemble_err: float) -> float:
    """Relative error reduction (%) over base learner: (base - ensemble) / base * 100.

    Matches the definition used in Freund & Schapire (1996, Section 3.4):
    e.g., 'On average, for FindAttrTest, boosting improved the error rate over using
    FindAttrTest alone by 55.2%'.
    """
    if base_err == 0.0:
        return 0.0
    return (base_err - ensemble_err) / base_err * 100.0


def win_tie_loss(
    errs_a: list[float],
    errs_b: list[float],
    margin: float = 2.0,
) -> tuple[int, int, int]:
    """Count wins, ties, losses of method A vs method B with a percentage-point margin (default 2%)."""
    wins = ties = losses = 0
    for a, b in zip(errs_a, errs_b):
        if b - a >= margin:
            wins += 1
        elif a - b >= margin:
            losses += 1
        else:
            ties += 1
    return wins, ties, losses

