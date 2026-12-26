"""Exact TreeSHAP contributions of an XGBoost pipeline, on the calibrated log-odds scale.

XGBoost computes TreeSHAP itself (``pred_contribs``), so no extra library is needed. The
contributions of one application plus the base value add up to the model's raw log-odds. Platt
scaling is linear in the log-odds, so multiplying by its slope keeps the sum exact:

    calibrated log-odds = base + sum of the contributions

A contribution describes how the model used a feature. It is not a causal effect.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fraudguard.decision.calibrator import PlattCalibrator
from fraudguard.models.strategies import TrainedPipeline


@dataclass(frozen=True)
class Explanation:
    contributions: pd.DataFrame  # one row per application, one column per feature
    base: float

    @property
    def log_odds(self) -> np.ndarray:
        return self.base + self.contributions.to_numpy().sum(axis=1)


def explain(
    pipeline: TrainedPipeline, calibrator: PlattCalibrator, features: pd.DataFrame
) -> Explanation:
    """Contributions for features prepared as in training (``TrainedPipeline.features``)."""
    import xgboost

    if pipeline.model_type != "xgboost" or pipeline.log_beta:
        raise ValueError("built-in contributions need an XGBoost pipeline without prior correction")
    prepared = pipeline.preprocessor.transform(features)
    booster = pipeline.model.get_booster()
    matrix = xgboost.DMatrix(prepared, enable_categorical=True)
    raw = booster.predict(matrix, pred_contribs=True).astype(np.float64)
    contributions = pd.DataFrame(
        raw[:, :-1] * calibrator.slope, columns=pipeline.columns, index=features.index
    )
    return Explanation(contributions, float(raw[0, -1] * calibrator.slope + calibrator.intercept))


def global_importance(explanation: Explanation, features: pd.DataFrame) -> list[dict[str, Any]]:
    """Mean absolute contribution per feature, largest first.

    ``direction`` is the rank correlation between a numeric feature's value and its
    contribution (positive: higher values push towards fraud); None for categories.
    """
    means = explanation.contributions.abs().mean()
    total = float(means.sum())
    rows = []
    for name in means.sort_values(ascending=False, kind="stable").index:
        direction = None
        if not isinstance(features[name].dtype, pd.CategoricalDtype):
            pair = pd.DataFrame(
                {"value": features[name], "push": explanation.contributions[name]}
            ).dropna()
            if pair["value"].nunique() > 1 and pair["push"].nunique() > 1:
                direction = float(pair.rank().corr().iloc[0, 1])
        rows.append(
            {
                "feature": str(name),
                "mean_absolute_contribution": float(means[name]),
                "share": float(means[name]) / total if total else 0.0,
                "direction": direction,
            }
        )
    return rows
