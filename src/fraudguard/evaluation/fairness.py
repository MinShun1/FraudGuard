"""Fairness diagnostics by age group (Phase 2 plan, section 2.2; protocol section 8.5).

The groups are those of the BAF authors: ``customer_age`` below 50 and 50 or above
(``configs/data.yaml``, ``fairness``). At a given threshold, each group's false-positive rate
and recall are reported, with the ratio of the lower false-positive rate to the higher one
(1 means equal rates). The decision policy has no group-specific thresholds; these numbers only
describe how its errors fall on each group.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from fraudguard.config import Project


@dataclass(frozen=True)
class GroupRates:
    group: str
    rows: int
    fraud: int
    legitimate: int
    fpr: float  # NaN if the group has no legitimate rows
    recall: float  # NaN if the group has no fraud rows


def age_groups(ages: ArrayLike, project: Project) -> np.ndarray:
    """Group label per row: ``"<50"`` or ``">=50"`` (threshold from the configuration)."""
    threshold = project.data.fairness.threshold
    values = np.asarray(ages, dtype=np.float64)
    return np.where(values >= threshold, f">={threshold:g}", f"<{threshold:g}")


def group_rates(
    labels: ArrayLike, scores: ArrayLike, groups: ArrayLike, threshold: float
) -> list[GroupRates]:
    """False-positive rate and recall per group when flagging scores >= ``threshold``."""
    y = np.asarray(labels).astype(bool)
    s = np.asarray(scores, dtype=np.float64)
    g = np.asarray(groups)
    if not (y.shape == s.shape == g.shape):
        raise ValueError("labels, scores and groups must have the same length")
    flagged = s >= threshold
    rates = []
    for name in sorted(np.unique(g).tolist()):
        member = g == name
        fraud = int((member & y).sum())
        legitimate = int((member & ~y).sum())
        rates.append(
            GroupRates(
                group=str(name),
                rows=int(member.sum()),
                fraud=fraud,
                legitimate=legitimate,
                fpr=int((member & ~y & flagged).sum()) / legitimate if legitimate else math.nan,
                recall=int((member & y & flagged).sum()) / fraud if fraud else math.nan,
            )
        )
    return rates


def fpr_ratio(rates: list[GroupRates]) -> float:
    """Lower group false-positive rate divided by the higher one (1 = equal; NaN if undefined)."""
    values = [rate.fpr for rate in rates if not math.isnan(rate.fpr)]
    if len(values) < 2 or max(values) == 0:
        return math.nan
    return min(values) / max(values)
