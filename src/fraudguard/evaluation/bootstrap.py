"""Bootstrap intervals (Phase 2 plan, section 2.1; protocol section 6).

Every bootstrap here is stratified: fraud and legitimate rows are resampled separately, with
replacement, so each resample keeps the class counts of the original set (and can never lose a
class). Resamples come from one seeded generator, so results are reproducible. Intervals are
percentile intervals (numpy's default linear interpolation).

- **Within-set metrics** (for example recall at 5% FPR) are recomputed on every resample, so a
  metric that finds its own threshold finds it again in each resample.
- **Fixed-threshold metrics** keep a threshold chosen elsewhere (for example on month 5) and
  only count outcomes on each resample.
- **Paired differences** resample the same rows for two models, each recomputing its own
  threshold; the interval of the difference drives the tie rule.
- **Two-sample differences** resample two disjoint sets independently (used by the leakage
  diagnostic, where the in-sample and holdout groups share no rows).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

Statistic = Callable[[np.ndarray], float]


@dataclass(frozen=True)
class Interval:
    """A point estimate with its bootstrap percentile interval."""

    estimate: float
    low: float
    high: float
    confidence: float
    resamples: int

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high


def _classes(labels: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels)
    if y.ndim != 1 or not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be a one-dimensional array of 0 and 1")
    fraud = np.flatnonzero(y == 1)
    legitimate = np.flatnonzero(y == 0)
    if fraud.size == 0 or legitimate.size == 0:
        raise ValueError("the set needs both fraud and legitimate rows")
    return fraud, legitimate


def stratified_resample(
    fraud: np.ndarray, legitimate: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Row positions of one stratified resample (class counts unchanged)."""
    return np.concatenate(
        [
            fraud[rng.integers(0, fraud.size, fraud.size)],
            legitimate[rng.integers(0, legitimate.size, legitimate.size)],
        ]
    )


def _interval(estimate: float, values: np.ndarray, confidence: float) -> Interval:
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0, 1)")
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return Interval(
        estimate=float(estimate),
        low=float(low),
        high=float(high),
        confidence=confidence,
        resamples=len(values),
    )


def bootstrap(
    labels: ArrayLike,
    statistic: Statistic,
    *,
    resamples: int,
    seed: int,
    confidence: float = 0.95,
) -> Interval:
    """Interval of ``statistic(row positions)`` over stratified resamples of one set."""
    fraud, legitimate = _classes(labels)
    rng = np.random.default_rng(seed)
    everything = np.arange(len(np.asarray(labels)))
    values = np.array(
        [statistic(stratified_resample(fraud, legitimate, rng)) for _ in range(resamples)]
    )
    return _interval(statistic(everything), values, confidence)


def metric_interval(
    labels: ArrayLike,
    scores: ArrayLike,
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    resamples: int,
    seed: int,
    confidence: float = 0.95,
) -> Interval:
    """Interval of ``metric(labels, scores)``, recomputed on every resample."""
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=np.float64)
    return bootstrap(
        y,
        lambda rows: metric(y[rows], s[rows]),
        resamples=resamples,
        seed=seed,
        confidence=confidence,
    )


def paired_difference(
    labels: ArrayLike,
    scores_a: ArrayLike,
    scores_b: ArrayLike,
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    resamples: int,
    seed: int,
    confidence: float = 0.95,
) -> Interval:
    """Interval of ``metric(a) - metric(b)``, both computed on the same resampled rows."""
    y = np.asarray(labels)
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if not (a.shape == b.shape == y.shape):
        raise ValueError("both score arrays must match the labels")
    return bootstrap(
        y,
        lambda rows: metric(y[rows], a[rows]) - metric(y[rows], b[rows]),
        resamples=resamples,
        seed=seed,
        confidence=confidence,
    )


def two_sample_difference(
    labels_a: ArrayLike,
    scores_a: ArrayLike,
    labels_b: ArrayLike,
    scores_b: ArrayLike,
    metric: Callable[[np.ndarray, np.ndarray], float],
    *,
    resamples: int,
    seed: int,
    confidence: float = 0.95,
) -> Interval:
    """Interval of ``metric(set A) - metric(set B)``, the two sets resampled independently."""
    ya, yb = np.asarray(labels_a), np.asarray(labels_b)
    sa, sb = np.asarray(scores_a, dtype=np.float64), np.asarray(scores_b, dtype=np.float64)
    fraud_a, legitimate_a = _classes(ya)
    fraud_b, legitimate_b = _classes(yb)
    rng = np.random.default_rng(seed)
    values = np.empty(resamples)
    for i in range(resamples):
        rows_a = stratified_resample(fraud_a, legitimate_a, rng)
        rows_b = stratified_resample(fraud_b, legitimate_b, rng)
        values[i] = metric(ya[rows_a], sa[rows_a]) - metric(yb[rows_b], sb[rows_b])
    return _interval(metric(ya, sa) - metric(yb, sb), values, confidence)
