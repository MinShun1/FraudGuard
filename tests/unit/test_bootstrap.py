"""Stratified, paired and two-sample bootstrap intervals."""

from __future__ import annotations

import numpy as np
import pytest

from fraudguard.evaluation.bootstrap import (
    bootstrap,
    metric_interval,
    paired_difference,
    stratified_resample,
    two_sample_difference,
)
from fraudguard.evaluation.metrics import rates_at_threshold, recall_at_fpr, roc_auc


def _data(seed: int = 0, n: int = 4000, signal: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < 0.05).astype(int)
    return labels, rng.normal(size=n) + signal * labels


def _recall(labels: np.ndarray, scores: np.ndarray) -> float:
    return recall_at_fpr(labels, scores, 0.05).recall


def test_resamples_keep_the_class_counts() -> None:
    labels, _ = _data()
    fraud, legitimate = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    rows = stratified_resample(fraud, legitimate, np.random.default_rng(0))
    assert len(rows) == len(labels)
    assert labels[rows].sum() == labels.sum()


def test_intervals_are_reproducible_from_the_seed() -> None:
    labels, scores = _data()
    first = metric_interval(labels, scores, roc_auc, resamples=200, seed=1)
    again = metric_interval(labels, scores, roc_auc, resamples=200, seed=1)
    other = metric_interval(labels, scores, roc_auc, resamples=200, seed=2)
    assert first == again
    assert (first.low, first.high) != (other.low, other.high)
    assert first.low <= first.estimate <= first.high
    assert first.resamples == 200 and first.confidence == 0.95


def test_within_set_thresholds_are_recomputed_but_fixed_ones_are_not() -> None:
    labels, scores = _data(seed=3)
    fixed = recall_at_fpr(labels, scores, 0.05).threshold
    # Recomputed in every resample: the achieved FPR never exceeds 5%.
    within = bootstrap(
        labels,
        lambda rows: recall_at_fpr(labels[rows], scores[rows], 0.05).fpr,
        resamples=300,
        seed=4,
    )
    assert within.high <= 0.05
    # Held fixed (view b): the FPR it achieves varies around 5% from resample to resample.
    held = bootstrap(
        labels,
        lambda rows: rates_at_threshold(labels[rows], scores[rows], fixed).fpr,
        resamples=300,
        seed=4,
    )
    assert held.high > 0.05


def test_paired_difference() -> None:
    labels, strong = _data(seed=5)
    rng = np.random.default_rng(6)
    weak = rng.normal(size=len(labels)) + 0.5 * labels
    same = paired_difference(labels, strong, strong, _recall, resamples=200, seed=7)
    assert (same.estimate, same.low, same.high) == (0.0, 0.0, 0.0)
    better = paired_difference(labels, strong, weak, _recall, resamples=200, seed=7)
    assert better.low > 0
    with pytest.raises(ValueError, match="match the labels"):
        paired_difference(labels, strong, weak[:-1], _recall, resamples=10, seed=7)


def test_two_sample_difference() -> None:
    labels_a, scores_a = _data(seed=8, signal=3.0)
    labels_b, scores_b = _data(seed=9, signal=0.5)
    interval = two_sample_difference(
        labels_a, scores_a, labels_b, scores_b, roc_auc, resamples=200, seed=10
    )
    assert interval.low > 0
    assert interval == two_sample_difference(
        labels_a, scores_a, labels_b, scores_b, roc_auc, resamples=200, seed=10
    )


def test_a_single_class_set_is_refused() -> None:
    with pytest.raises(ValueError, match="both fraud and legitimate"):
        bootstrap(np.zeros(10, int), lambda rows: 0.0, resamples=5, seed=0)
