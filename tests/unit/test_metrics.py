"""Recall at a false-positive-rate limit: the protocol's definition and its reference."""

from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import roc_curve

from fraudguard.evaluation.metrics import (
    expected_flagged_share,
    pr_auc,
    rates_at_threshold,
    recall_at_fpr,
    roc_auc,
    top_share,
)


def _reference(labels: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    """The protocol's reference: roc_curve without dropping points, best recall within the limit."""
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return float(tpr[fpr <= max_fpr].max())


@pytest.mark.parametrize("seed", range(20))
def test_matches_the_roc_curve_reference_with_ties(seed: int) -> None:
    rng = np.random.default_rng(seed)
    labels = (rng.random(3000) < 0.05).astype(int)
    labels[:2] = [0, 1]
    # Rounded scores create many tied blocks, including blocks mixing both classes.
    scores = np.round(rng.normal(size=3000) + 1.5 * labels, 1)
    for max_fpr in (0.0, 0.01, 0.05, 0.2, 1.0):
        assert recall_at_fpr(labels, scores, max_fpr).recall == pytest.approx(
            _reference(labels, scores, max_fpr), abs=1e-12
        )


def test_tied_scores_are_never_split() -> None:
    # 20 legitimate rows; a 5% limit allows one false positive. The top block holds two
    # legitimate rows and one fraud, so including it would give FPR 10%: it stays unflagged.
    labels = np.array([0, 0, 1] + [1] + [0] * 18)
    scores = np.array([0.9, 0.9, 0.9] + [0.5] + [0.1] * 18)
    result = recall_at_fpr(labels, scores, 0.05)
    assert result.recall == 0.0
    assert math.isinf(result.threshold)
    assert result.fpr == 0.0


def test_a_rate_exactly_at_the_limit_is_allowed() -> None:
    # 100 legitimate rows. The 0.9 block holds one fraud and five legitimate rows: flagging it
    # gives exactly 5% FPR, which is allowed, so the second fraud counts (with a strict limit
    # the answer would be 0.5 at threshold 0.95).
    labels = np.array([1, 1] + [0] * 100)
    scores = np.array([0.95, 0.9] + [0.9] * 5 + [0.1] * 95)
    result = recall_at_fpr(labels, scores, 0.05)
    assert result.fpr == 0.05
    assert result.recall == 1.0
    assert result.threshold == 0.9


def test_perfect_separation() -> None:
    labels = np.array([0] * 50 + [1] * 5)
    scores = np.r_[np.linspace(0, 0.4, 50), np.linspace(0.6, 1, 5)]
    assert recall_at_fpr(labels, scores).recall == 1.0


def test_auc_metrics_match_scikit_learn() -> None:
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(5)
    labels = (rng.random(5000) < 0.03).astype(int)
    labels[:2] = [0, 1]
    scores = np.round(rng.normal(size=5000) + labels, 2)  # ties included
    assert roc_auc(labels, scores) == roc_auc_score(labels, scores)
    assert pr_auc(labels, scores) == average_precision_score(labels, scores)


def test_rates_at_a_fixed_threshold() -> None:
    labels = np.array([1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.4, 0.8, 0.3, 0.2, 0.1])
    rates = rates_at_threshold(labels, scores, 0.4)
    assert (rates.recall, rates.fpr, rates.precision, rates.flagged_share) == (
        1.0,
        0.25,
        2 / 3,
        0.5,
    )
    nothing = rates_at_threshold(labels, scores, 2.0)
    assert nothing.recall == 0.0 and math.isnan(nothing.precision)


def test_top_share_keeps_a_tied_block_at_the_cut_out() -> None:
    labels = np.array([1, 0, 1] + [0] * 7)
    scores = np.array([0.9, 0.9, 0.8] + [0.1] * 7)
    # 10% allows one row, but the top block has two tied rows: it stays out.
    assert top_share(labels, scores, 0.1).flagged_share == 0.0
    at_20 = top_share(labels, scores, 0.2)
    assert (at_20.flagged_share, at_20.recall, at_20.precision) == (0.2, 0.5, 0.5)
    at_30 = top_share(labels, scores, 0.3)
    assert (at_30.recall, at_30.precision) == (1.0, 2 / 3)


def test_flagged_share_identity() -> None:
    rng = np.random.default_rng(6)
    labels = (rng.random(4000) < 0.02).astype(int)
    scores = rng.normal(size=4000) + 2 * labels
    found = recall_at_fpr(labels, scores, 0.05)
    rates = rates_at_threshold(labels, scores, found.threshold)
    prevalence = labels.mean()
    assert rates.flagged_share == pytest.approx(
        expected_flagged_share(rates.fpr, rates.recall, prevalence)
    )


@pytest.mark.parametrize(
    ("labels", "scores", "message"),
    [
        ([0, 0, 0], [0.1, 0.2, 0.3], "both fraud and legitimate"),
        ([1, 1], [0.1, 0.2], "both fraud and legitimate"),
        ([0, 1, 2], [0.1, 0.2, 0.3], "0 \\(legitimate\\) or 1"),
        ([0, 1], [0.1, float("nan")], "NaN"),
        ([0, 1], [0.1], "same length"),
    ],
)
def test_invalid_input_is_refused(labels, scores, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        recall_at_fpr(labels, scores)
