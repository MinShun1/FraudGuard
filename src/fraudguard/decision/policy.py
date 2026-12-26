"""Approve, review or decline: thresholds, capacity price and simulated outcomes.

Protocol section 8, with the assumptions in ``configs/policy.yaml``. For a calibrated fraud
probability ``p`` the expected cost of each action is

    approve : p * C_FN
    review  : C_R + lambda + p * (1 - r) * C_FN
    decline : (1 - p) * C_D

and the cheapest action gives two thresholds. ``lambda`` is the capacity price: the smallest
extra cost per review that keeps the review share within the capacity ``k``. It is fitted on
out-of-fold probabilities only. Every cost is a simulated assumption, so every cost result is
"simulated under the stated assumptions", never an observed or expected saving.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from fraudguard.decision.calibrator import OUT_OF_FOLD, CalibratedProbabilities

APPROVE, REVIEW, DECLINE = 0, 1, 2
ACTIONS = ("approve", "review", "decline")
PRICE_TOLERANCE = 1e-3  # currency units


@dataclass(frozen=True)
class Assumptions:
    """The five simulated inputs, named as in ``configs/policy.yaml``."""

    cost_missed_fraud: float  # C_FN
    cost_review: float  # C_R
    cost_declined_legitimate: float  # C_D
    review_effectiveness: float  # r
    review_capacity: float  # k

    def __post_init__(self) -> None:
        costs = (self.cost_missed_fraud, self.cost_review, self.cost_declined_legitimate)
        if not all(math.isfinite(cost) and cost > 0 for cost in costs):
            raise ValueError("costs must be positive numbers")
        if not 0 < self.review_effectiveness <= 1:
            raise ValueError("review_effectiveness must lie in (0, 1]")
        if not 0 < self.review_capacity < 1:
            raise ValueError("review_capacity must lie in (0, 1)")


@dataclass(frozen=True)
class Policy:
    """Approve below ``review_from``, decline from ``decline_from``, review in between."""

    review_from: float
    decline_from: float
    capacity_price: float
    assumptions: Assumptions

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> Policy:
        return cls(**(values | {"assumptions": Assumptions(**values["assumptions"])}))


def policy_for(assumptions: Assumptions, capacity_price: float = 0.0) -> Policy:
    """The cheapest-action thresholds. No data enters except through the capacity price."""
    if capacity_price < 0:
        raise ValueError("the capacity price cannot be negative")
    a = assumptions
    review_cost = a.cost_review + capacity_price
    review_from = review_cost / (a.review_effectiveness * a.cost_missed_fraud)
    decline_from = (a.cost_declined_legitimate - review_cost) / (
        (1 - a.review_effectiveness) * a.cost_missed_fraud + a.cost_declined_legitimate
    )
    if review_from >= decline_from:  # a review is never the cheapest action
        review_from = decline_from = a.cost_declined_legitimate / (
            a.cost_missed_fraud + a.cost_declined_legitimate
        )
    return Policy(review_from, decline_from, capacity_price, a)


def _actions(values: np.ndarray, policy: Policy) -> np.ndarray:
    return np.where(
        values >= policy.decline_from,
        DECLINE,
        np.where(values >= policy.review_from, REVIEW, APPROVE),
    )


def decide(probabilities: CalibratedProbabilities, policy: Policy) -> np.ndarray:
    """0 approve, 1 review, 2 decline. Refuses scores that did not come from a calibrator."""
    if not isinstance(probabilities, CalibratedProbabilities):
        raise TypeError("the policy takes calibrated probabilities only")
    return _actions(probabilities.values, policy)


def fit_policy(probabilities: CalibratedProbabilities, assumptions: Assumptions) -> Policy:
    """The policy with the smallest capacity price that keeps reviews within the capacity.

    Raising the price only ever removes applications from the review band (at both ends), so
    the review share never rises with it and a one-dimensional search is exact, up to
    ``PRICE_TOLERANCE``. Tied probabilities leave the band together.
    """
    if (
        not isinstance(probabilities, CalibratedProbabilities)
        or probabilities.source != OUT_OF_FOLD
    ):
        raise ValueError("the capacity price is fitted on out-of-fold probabilities only")
    ordered = np.sort(probabilities.values)

    def fits(price: float) -> bool:
        policy = policy_for(assumptions, price)
        low, high = np.searchsorted(ordered, [policy.review_from, policy.decline_from])
        return (high - low) / len(ordered) <= assumptions.review_capacity

    if fits(0.0):
        return policy_for(assumptions)
    low, high = 0.0, assumptions.cost_declined_legitimate  # at this price nothing is reviewed
    while high - low > PRICE_TOLERANCE:
        middle = (low + high) / 2
        low, high = (low, middle) if fits(middle) else (middle, high)
    return policy_for(assumptions, high)


def outcomes(labels: ArrayLike, actions: ArrayLike, assumptions: Assumptions) -> dict[str, Any]:
    """What the actions lead to. Reviews catch the share ``r`` of fraud (expected values)."""
    y, action = np.asarray(labels).astype(bool), np.asarray(actions)
    if y.shape != action.shape or not y.any() or y.all():
        raise ValueError("labels and actions must match and contain both classes")
    fraud = np.bincount(action[y], minlength=3)
    legitimate = np.bincount(action[~y], minlength=3)
    return outcomes_from_counts(fraud, legitimate, assumptions)


def outcomes_from_counts(
    fraud: np.ndarray, legitimate: np.ndarray, assumptions: Assumptions
) -> dict[str, Any]:
    """Outcomes from the number of fraud and legitimate rows per action."""
    a = assumptions
    per_action = fraud + legitimate
    rows, n_fraud, n_legitimate = int(per_action.sum()), int(fraud.sum()), int(legitimate.sum())
    caught = fraud[DECLINE] + a.review_effectiveness * fraud[REVIEW]
    cost = {
        "missed_fraud": float((n_fraud - caught) * a.cost_missed_fraud),
        "reviews": float(per_action[REVIEW] * a.cost_review),
        "declined_legitimate": float(legitimate[DECLINE] * a.cost_declined_legitimate),
    }

    def share(part: float, whole: float) -> float | None:
        return float(part / whole) if whole else None

    return {
        "rows": rows,
        "fraud": n_fraud,
        "counts": {
            name: {"fraud": int(fraud[i]), "legitimate": int(legitimate[i])}
            for i, name in enumerate(ACTIONS)
        },
        "review_share": per_action[REVIEW] / rows,
        "decline_share": per_action[DECLINE] / rows,
        "fraud_flagged": float((fraud[REVIEW] + fraud[DECLINE]) / n_fraud),
        "fraud_caught": float(caught / n_fraud),
        "policy_fpr": float((legitimate[REVIEW] + legitimate[DECLINE]) / n_legitimate),
        "legitimate_declined": float(legitimate[DECLINE] / n_legitimate),
        "review_precision": share(fraud[REVIEW], per_action[REVIEW]),
        "decline_precision": share(fraud[DECLINE], per_action[DECLINE]),
        "simulated_cost": cost | {"total": sum(cost.values())},
        "simulated_cost_per_1000": sum(cost.values()) / rows * 1000,
    }


def approve_all(labels: ArrayLike) -> np.ndarray:
    """Simple baseline: no screening at all."""
    return np.full(len(np.asarray(labels)), APPROVE)


def review_top_share(raw_scores: ArrayLike, share: float) -> np.ndarray:
    """Simple baseline: review the highest-scoring ``share`` and approve the rest.

    A block of tied scores at the cut stays out if it would exceed the share.
    """
    scores = np.asarray(raw_scores, dtype=np.float64)
    ordered = np.sort(scores)[::-1]
    slots = math.floor(share * len(scores))
    if slots == 0:
        return np.full(len(scores), APPROVE)
    cut = ordered[slots - 1]
    if slots < len(scores) and ordered[slots] == cut:
        return np.where(scores > cut, REVIEW, APPROVE)
    return np.where(scores >= cut, REVIEW, APPROVE)
