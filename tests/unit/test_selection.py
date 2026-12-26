"""The pre-registered tie rule for choosing the champion."""

from __future__ import annotations

import numpy as np
import pytest

from fraudguard.evaluation.bootstrap import Interval
from fraudguard.evaluation.selection import (
    Finalist,
    UnresolvedTieError,
    clearly_worse,
    select_champion,
)

SETTINGS = {"max_fpr": 0.05, "resamples": 200, "seed": 0}


def _labels_and_base(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = (rng.random(3000) < 0.05).astype(int)
    return labels, rng.normal(size=3000) + 3 * labels


def test_a_clear_winner_needs_no_tie_break() -> None:
    labels, strong = _labels_and_base()
    weak = np.random.default_rng(1).normal(size=3000) + 0.5 * labels
    result = select_champion(
        labels, [Finalist("weak", weak, 2), Finalist("strong", strong, 3)], **SETTINGS
    )
    assert (result.champion, result.leader) == ("strong", "strong")
    assert result.recall_differences["weak"].high < 0
    assert result.pr_auc == {}


def test_pr_auc_settles_a_tie_on_recall() -> None:
    labels, base = _labels_and_base()
    # Ten legitimate rows planted at the very top of the ranking...
    worse = base.copy()
    worse[np.flatnonzero(labels == 0)[:10]] = 10 + np.arange(10)
    # ...then the 30 highest scores reversed: the same 30 rows stay above every 5%-FPR cut
    # (equal recall in every resample), but fraud now leads the ranking (higher PR-AUC).
    top = np.argsort(-worse)[:30]
    better = worse.copy()
    better[top] = worse[top][::-1]
    result = select_champion(
        labels, [Finalist("worse", worse, 1), Finalist("better", better, 3)], **SETTINGS
    )
    assert result.leader == "worse"  # equal recall: the first finalist leads
    assert result.recall_differences["better"].contains(0.0)
    assert result.pr_auc["better"] > result.pr_auc["worse"]
    assert result.champion == "better"  # PR-AUC comes before simplicity
    assert any("PR-AUC settles" in step for step in result.steps)


def test_the_simpler_pipeline_settles_a_full_tie() -> None:
    labels, base = _labels_and_base()
    result = select_champion(
        labels,
        [Finalist("complex", base, 4), Finalist("simple", base.copy(), 2)],
        **SETTINGS,
    )
    assert result.champion == "simple"
    assert any("simpler pipeline" in step for step in result.steps)


def test_synthetic_oversampling_counts_as_less_simple() -> None:
    labels, base = _labels_and_base()
    result = select_champion(
        labels,
        [
            Finalist("smote", base, 1, synthetic_oversampling=True),
            Finalist("plain", base.copy(), 3),
        ],
        **SETTINGS,
    )
    assert result.champion == "plain"


def test_latency_settles_what_simplicity_cannot() -> None:
    labels, base = _labels_and_base()
    result = select_champion(
        labels,
        [
            Finalist("slow", base, 2, latency_ms_per_1000_rows=9.0),
            Finalist("fast", base.copy(), 2, latency_ms_per_1000_rows=3.0),
        ],
        **SETTINGS,
    )
    assert result.champion == "fast"


def test_an_exact_tie_is_left_to_the_owner() -> None:
    labels, base = _labels_and_base()
    with pytest.raises(UnresolvedTieError, match="latency is needed"):
        select_champion(labels, [Finalist("a", base, 2), Finalist("b", base.copy(), 2)], **SETTINGS)
    with pytest.raises(UnresolvedTieError, match="owner decides"):
        select_champion(
            labels,
            [
                Finalist("a", base, 2, latency_ms_per_1000_rows=5.0),
                Finalist("b", base.copy(), 2, latency_ms_per_1000_rows=5.0),
            ],
            **SETTINGS,
        )


def test_a_constant_shift_of_log_odds_changes_nothing() -> None:
    labels, strong = _labels_and_base()
    weak = np.random.default_rng(2).normal(size=3000) + 1.5 * labels
    plain = select_champion(labels, [Finalist("a", strong, 2), Finalist("b", weak, 2)], **SETTINGS)
    shifted = select_champion(
        labels, [Finalist("a", strong + 5.0, 2), Finalist("b", weak - 3.0, 2)], **SETTINGS
    )
    assert shifted.champion == plain.champion
    assert shifted.recall_at_fpr == plain.recall_at_fpr
    assert shifted.recall_differences == plain.recall_differences


@pytest.mark.parametrize(
    ("low", "high", "worse"),
    [(-0.03, -0.01, True), (-0.02, 0.0, False), (-0.01, 0.02, False), (0.01, 0.03, False)],
)
def test_only_an_interval_entirely_below_zero_eliminates(low: float, high: float, worse: bool):
    interval = Interval(
        estimate=(low + high) / 2, low=low, high=high, confidence=0.95, resamples=1000
    )
    assert clearly_worse(interval) is worse


def test_every_comparison_uses_the_same_resamples() -> None:
    labels, strong = _labels_and_base()
    rng = np.random.default_rng(3)
    other = rng.normal(size=3000) + 2.8 * labels
    third = rng.normal(size=3000) + 2.6 * labels
    result = select_champion(
        labels,
        [Finalist("strong", strong, 2), Finalist("other", other, 2), Finalist("third", third, 2)],
        **SETTINGS,
    )
    # Recomputing one comparison on its own, with the same seed, gives the same interval.
    from fraudguard.evaluation.bootstrap import paired_difference
    from fraudguard.evaluation.metrics import recall_at_fpr

    def recall(y: np.ndarray, s: np.ndarray) -> float:
        return recall_at_fpr(y, s, 0.05).recall

    leader_scores = {"strong": strong, "other": other, "third": third}[result.leader]
    for name, scores in (("other", other), ("third", third), ("strong", strong)):
        if name == result.leader:
            continue
        alone = paired_difference(labels, scores, leader_scores, recall, resamples=200, seed=0)
        assert result.recall_differences[name] == alone


def test_invalid_finalists_are_refused() -> None:
    labels, base = _labels_and_base()
    with pytest.raises(ValueError, match="unique names"):
        select_champion(labels, [Finalist("a", base, 1), Finalist("a", base, 1)], **SETTINGS)
    with pytest.raises(ValueError, match="match the labels"):
        select_champion(labels, [Finalist("a", base[:-1], 1)], **SETTINGS)
