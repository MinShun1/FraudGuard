"""Exact ties: when two candidates count as tied, and the order that resolves them (A1.11).

**Definition.** Recall at 5% FPR is a fraction of integer counts: the fraud cases flagged at
the threshold over the fraud cases among the evaluation rows. Candidates are compared on these
exact fractions; a mean over folds is the exact mean of the folds' fractions. Floating-point
rounding can therefore neither create a tie nor hide one: two mathematically equal means of
fractions with different denominators can differ in their last floating-point bit (for
example 1/1000 and 10/1200 against 6/1000 and 4/1200, both 7/1500), and such a pair is tied.
On a single evaluation set every candidate has the same fraud count, so comparing the float
recalls there is the same as comparing detected counts.

PR-AUC, the secondary criterion, has no integer form: two PR-AUC values (or means over folds,
computed with ``math.fsum``) tie only when they are identical. There is no tolerance anywhere.

**Order of resolution** wherever candidates are ranked: the higher recall; on an exact tie, the
higher PR-AUC (its mean over folds where the recall is a mean); on an exact tie in both, the
incoming order, which each caller states: the configured type order in Stage A, the Stage A
ranking in the stability check, the earlier trial in a Stage B search. Stage C uses the A1.10
rule (``fraudguard.evaluation.selection``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any


def exact_recall(detected: int, positives: int) -> Fraction:
    """Recall as the exact fraction detected / positives."""
    if positives < 1 or not 0 <= detected <= positives:
        raise ValueError(f"invalid counts: {detected} detected of {positives} fraud cases")
    return Fraction(detected, positives)


def exact_mean_recall(counts: Sequence[tuple[int, int]]) -> Fraction:
    """The exact mean of the folds' recall fractions."""
    if not counts:
        raise ValueError("at least one fold is needed")
    return sum((exact_recall(d, n) for d, n in counts), Fraction(0)) / len(counts)


def fold_counts(metrics: Mapping[str, Any]) -> tuple[int, int]:
    """(detected, fraud cases) of one fold's metrics, checked against its float recall."""
    detected, positives = int(metrics["detected_fraud"]), int(metrics["eval_fraud"])
    if detected / positives != metrics["recall_at_fpr"]:
        raise ValueError(
            f"counts {detected}/{positives} do not match recall {metrics['recall_at_fpr']!r}"
        )
    return detected, positives


def mean_of(values: Sequence[float]) -> float:
    """Mean of floats, correctly rounded and independent of their order."""
    if not values:
        raise ValueError("at least one value is needed")
    return math.fsum(values) / len(values)


def rank_key(
    counts: Sequence[tuple[int, int]], pr_aucs: Sequence[float], incoming: int
) -> tuple[Fraction, float, int]:
    """Sort key, ascending = better: exact recall, then PR-AUC, then the incoming order."""
    return (-exact_mean_recall(counts), -mean_of(pr_aucs), incoming)


def as_text(value: Fraction) -> str:
    """An exact fraction for reports, e.g. ``7/1500``."""
    return f"{value.numerator}/{value.denominator}"
