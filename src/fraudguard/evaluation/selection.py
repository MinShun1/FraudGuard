"""Champion selection with the pre-registered tie rule (protocol section 6 and A1.10).

Operational rule, fixed before any Stage C result (owner's clarification, 2026-12-21). The
order of the tie-breaks is the approved one and does not change.

1. **Leader.** Every finalist is scored on the same month-5 rows. Its recall at 5% FPR is the
   highest recall at an empirical FPR of at most 5% (tied scores never split). The leader is
   the finalist with the highest recall; with exactly equal values, the first in the given
   order (the paired comparison then treats them as tied).
2. **Paired bootstrap.** For every other finalist, the difference recall(finalist) minus
   recall(leader) is bootstrapped: 1,000 resamples (``metrics.bootstrap`` in
   ``configs/training.yaml``), each drawing the fraud rows and the legitimate rows separately,
   with replacement, so both class counts stay fixed. In each resample both models are scored
   on exactly the same rows, and each recomputes its own 5%-FPR threshold. The interval is the
   2.5th to 97.5th percentile of the 1,000 differences. Every comparison uses the same seed, so
   every finalist meets the same 1,000 resamples.
3. **Better or tied.** A finalist is clearly worse than the leader only if its whole interval
   lies below zero (upper bound < 0); it is then out. Otherwise it is tied with the leader: the
   interval includes zero, or, in a case not expected but possible with percentile intervals,
   lies entirely above zero (recorded in the steps). So the leader is better than a finalist
   exactly when that finalist's interval lies below zero. No multiple-comparison adjustment.
4. **Tie-breaks**, applied only to the leader and the finalists tied with it, in this order:
   a. PR-AUC by the same procedure: the PR-AUC leader is the highest PR-AUC; another tied
      finalist is out only if its PR-AUC difference interval lies entirely below zero;
   b. the simpler pipeline: no synthetic oversampling first, then the fewest pre-registered
      pipeline steps (``fraudguard.features.pipeline.pipeline_steps``);
   c. the lowest inference latency (median milliseconds per 1,000 rows, measured as
      pre-registered in ``latency`` of ``configs/training.yaml``);
   d. finalists still exactly tied after all three: the owner decides (no further rule).

Every step compares rankings only, so a monotone change of a finalist's scores (for example the
S3 prior correction, a constant shift of its log-odds) cannot change the outcome. "Exactly
equal" follows ``fraudguard.evaluation.ties`` (protocol A1.11): all finalists are scored on the
same month-5 rows, so equal recall means the same number of fraud cases detected; PR-AUC and
latency values are equal only when identical (no tolerance).

**Reading the intervals** (owner's methodological note before M5): the bootstrap intervals are
an operational device of this pre-registered rule, not independent statistical inference. The
leader is chosen on the same month-5 rows the intervals are computed on, and no correction for
multiple comparisons is applied, so an interval must not be reported as a test of whether one
model is better than another.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

from fraudguard.evaluation.bootstrap import Interval, paired_difference
from fraudguard.evaluation.metrics import pr_auc, recall_at_fpr

Metric = Callable[[np.ndarray, np.ndarray], float]


class UnresolvedTieError(RuntimeError):
    """Finalists remain tied after every pre-registered tie-break: the owner decides."""


@dataclass(frozen=True)
class Finalist:
    name: str
    scores: np.ndarray
    preprocessing_steps: int
    synthetic_oversampling: bool = False
    latency_ms_per_1000_rows: float | None = None

    @property
    def simplicity(self) -> tuple[int, int]:
        """Lower is simpler: synthetic oversampling first, then preprocessing steps."""
        return (int(self.synthetic_oversampling), self.preprocessing_steps)


@dataclass
class Selection:
    champion: str
    leader: str
    recall_at_fpr: dict[str, float]
    recall_differences: dict[str, Interval]
    pr_auc: dict[str, float] = field(default_factory=dict)
    pr_auc_differences: dict[str, Interval] = field(default_factory=dict)
    steps: list[str] = field(default_factory=list)


def clearly_worse(interval: Interval) -> bool:
    """A finalist leaves the tied set only if its whole difference interval lies below zero."""
    return interval.high < 0


def select_champion(
    labels: ArrayLike,
    finalists: Sequence[Finalist],
    *,
    max_fpr: float,
    resamples: int,
    seed: int,
    confidence: float = 0.95,
) -> Selection:
    """Apply the tie rule and return the champion with every comparison made."""
    y = np.asarray(labels)
    names = [finalist.name for finalist in finalists]
    if not finalists or len(set(names)) != len(names):
        raise ValueError("finalists must be non-empty and have unique names")
    for finalist in finalists:
        if np.asarray(finalist.scores).shape != y.shape:
            raise ValueError(f"{finalist.name}: scores must match the labels")

    def recall(labels_: np.ndarray, scores_: np.ndarray) -> float:
        return recall_at_fpr(labels_, scores_, max_fpr).recall

    def bootstrap_difference(a: Finalist, b: Finalist, metric: Metric) -> Interval:
        return paired_difference(
            y, a.scores, b.scores, metric, resamples=resamples, seed=seed, confidence=confidence
        )

    def keep_unless_clearly_worse(
        candidates: Sequence[Finalist], best: Finalist, metric: Metric, label: str
    ) -> tuple[list[Finalist], dict[str, Interval]]:
        kept, intervals = [best], {}
        for candidate in candidates:
            if candidate is best:
                continue
            interval = bootstrap_difference(candidate, best, metric)
            intervals[candidate.name] = interval
            if clearly_worse(interval):
                continue
            kept.append(candidate)
            if interval.low > 0:
                selection.steps.append(
                    f"Note: {candidate.name}'s {label} interval lies entirely above 0 although "
                    f"{best.name} has the higher point estimate; it stays tied."
                )
        return kept, intervals

    primary = {f.name: recall(y, np.asarray(f.scores, dtype=np.float64)) for f in finalists}
    leader = max(finalists, key=lambda f: primary[f.name])
    selection = Selection(
        champion=leader.name, leader=leader.name, recall_at_fpr=primary, recall_differences={}
    )
    selection.steps.append(
        f"Leader by recall at {max_fpr:.0%} FPR: {leader.name} ({primary[leader.name]:.4f})."
    )
    tied, selection.recall_differences = keep_unless_clearly_worse(
        finalists, leader, recall, "recall"
    )
    if len(tied) == 1:
        selection.steps.append("Every other finalist is clearly worse: the leader is champion.")
        return selection
    selection.steps.append(
        "Tied with the leader (difference interval not entirely below 0): "
        + ", ".join(f.name for f in tied[1:])
        + "."
    )

    selection.pr_auc = {f.name: pr_auc(y, f.scores) for f in tied}
    pr_leader = max(tied, key=lambda f: selection.pr_auc[f.name])
    remaining, selection.pr_auc_differences = keep_unless_clearly_worse(
        tied, pr_leader, pr_auc, "PR-AUC"
    )
    if len(remaining) == 1:
        selection.champion = pr_leader.name
        selection.steps.append(f"PR-AUC settles the tie: {pr_leader.name}.")
        return selection
    selection.steps.append("Still tied on PR-AUC: " + ", ".join(f.name for f in remaining) + ".")

    simplest = min(f.simplicity for f in remaining)
    remaining = [f for f in remaining if f.simplicity == simplest]
    if len(remaining) == 1:
        selection.champion = remaining[0].name
        selection.steps.append(f"The simpler pipeline settles the tie: {remaining[0].name}.")
        return selection

    latencies = {f.name: f.latency_ms_per_1000_rows for f in remaining}
    if any(value is None for value in latencies.values()):
        raise UnresolvedTieError(
            "inference latency is needed to settle the tie between "
            + ", ".join(f.name for f in remaining)
        )
    fastest = min(value for value in latencies.values() if value is not None)
    remaining = [f for f in remaining if latencies[f.name] == fastest]
    if len(remaining) == 1:
        selection.champion = remaining[0].name
        selection.steps.append(f"Lower inference latency settles the tie: {remaining[0].name}.")
        return selection
    raise UnresolvedTieError(
        "exact tie after every pre-registered tie-break between "
        + ", ".join(f.name for f in remaining)
        + "; the owner decides"
    )
