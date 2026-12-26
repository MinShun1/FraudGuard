"""Model-comparison metrics (protocol amendment A1.2).

The primary metric is recall at a 5% false-positive rate: the highest recall over every score
threshold whose empirical false-positive rate is at most 5%. An application is flagged when its
score is at or above the threshold. Candidate thresholds are the distinct scores plus "flag
nothing"; applications with equal scores are always on the same side, so a tied block that would
push the false-positive rate above the limit stays unflagged. There is no interpolation and no
random tie breaking. This matches scikit-learn's ``roc_curve(..., drop_intermediate=False)``
followed by the maximum recall where the false-positive rate is at most the limit.

Also here (milestone M3; Phase 2 plan, section 2.2): ROC-AUC (tied scores count as half),
PR-AUC (average precision: step-wise, no interpolation), recall and false-positive rate at a
fixed threshold, precision and recall when reviewing the top k share of applications, and the
identity linking a false-positive rate to the share of applications flagged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class RecallAtFpr:
    """Recall at a false-positive-rate limit, with the threshold and the rate it achieves."""

    recall: float
    threshold: float  # flag scores >= threshold; infinity means "flag nothing"
    fpr: float  # achieved false-positive rate, at most the limit


def _validated(labels: ArrayLike, scores: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.shape != y.shape:
        raise ValueError("labels and scores must be one-dimensional and the same length")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 (legitimate) or 1 (fraud)")
    if np.isnan(s).any():
        raise ValueError("scores must not contain NaN")
    y = y.astype(bool)
    if y.all() or not y.any():
        raise ValueError("the evaluated set needs both fraud and legitimate rows")
    return y, s


def recall_at_fpr(labels: ArrayLike, scores: ArrayLike, max_fpr: float = 0.05) -> RecallAtFpr:
    """Highest recall at an empirical false-positive rate of at most ``max_fpr``."""
    if not 0 <= max_fpr <= 1:
        raise ValueError("max_fpr must lie in [0, 1]")
    y, s = _validated(labels, scores)
    order = np.argsort(-s, kind="stable")
    sorted_scores, sorted_labels = s[order], y[order]
    # Last position of each block of equal scores, from the highest score down.
    block_end = np.append(np.flatnonzero(np.diff(sorted_scores)), len(sorted_scores) - 1)
    true_positives = np.cumsum(sorted_labels)[block_end]
    false_positives = np.cumsum(~sorted_labels)[block_end]
    recall = true_positives / y.sum()
    fpr = false_positives / (~y).sum()
    allowed = np.flatnonzero(fpr <= max_fpr)
    if allowed.size == 0:
        return RecallAtFpr(recall=0.0, threshold=math.inf, fpr=0.0)
    best = allowed[-1]  # both rates grow as the threshold falls: the last allowed block wins
    return RecallAtFpr(
        recall=float(recall[best]),
        threshold=float(sorted_scores[block_end[best]]),
        fpr=float(fpr[best]),
    )


def roc_auc(labels: ArrayLike, scores: ArrayLike) -> float:
    """ROC-AUC; a tied fraud-legitimate pair counts as half."""
    from sklearn.metrics import roc_auc_score

    y, s = _validated(labels, scores)
    return float(roc_auc_score(y, s))


def pr_auc(labels: ArrayLike, scores: ArrayLike) -> float:
    """PR-AUC as average precision: step-wise, no interpolation between points."""
    from sklearn.metrics import average_precision_score

    y, s = _validated(labels, scores)
    return float(average_precision_score(y, s))


@dataclass(frozen=True)
class RatesAtThreshold:
    """Outcome of flagging every application with a score at or above ``threshold``."""

    threshold: float
    recall: float
    fpr: float
    precision: float  # NaN when nothing is flagged
    flagged_share: float


def rates_at_threshold(labels: ArrayLike, scores: ArrayLike, threshold: float) -> RatesAtThreshold:
    """Recall, false-positive rate, precision and flagged share at a fixed threshold."""
    y, s = _validated(labels, scores)
    flagged = s >= threshold
    true_positives = int((flagged & y).sum())
    return RatesAtThreshold(
        threshold=float(threshold),
        recall=true_positives / int(y.sum()),
        fpr=int((flagged & ~y).sum()) / int((~y).sum()),
        precision=true_positives / int(flagged.sum()) if flagged.any() else math.nan,
        flagged_share=float(flagged.mean()),
    )


def top_share(labels: ArrayLike, scores: ArrayLike, share: float) -> RatesAtThreshold:
    """Rates when reviewing the highest-scoring ``share`` of applications.

    Applications are flagged by score from the top; a block of tied scores at the cut stays
    out if including it would flag more than ``share`` of all applications.
    """
    if not 0 <= share <= 1:
        raise ValueError("share must lie in [0, 1]")
    y, s = _validated(labels, scores)
    sorted_scores = np.sort(s)[::-1]
    block_end = np.append(np.flatnonzero(np.diff(sorted_scores)), len(sorted_scores) - 1)
    counts = block_end + 1
    allowed = np.flatnonzero(counts / len(s) <= share)
    if allowed.size == 0:
        return rates_at_threshold(y.astype(int), s, math.inf)
    return rates_at_threshold(y.astype(int), s, float(sorted_scores[block_end[allowed[-1]]]))


def expected_flagged_share(fpr: float, recall: float, prevalence: float) -> float:
    """Share of all applications flagged: FPR x (1 - p) + recall x p (plan section 2.6)."""
    return fpr * (1 - prevalence) + recall * prevalence
