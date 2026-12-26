"""Descriptive comparisons of feature variants on the development folds (milestone M2).

One fixed model, LightGBM with the notebook's settings, is trained on each development fold's
full fit months under every variant and scored on that fold's evaluation month. Only the
variant differs: folds, rows, model, seed, thread count, preprocessing recipe (native) and
metric definitions are shared, so the comparisons are consistent with one another. Month 5 is
never returned to this code. Results are descriptive and change nothing in the pre-registered
pipeline.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from fraudguard.config import Project
from fraudguard.data.splits import load_development_frame
from fraudguard.evaluation.metrics import recall_at_fpr
from fraudguard.training_config import TrainingConfig

MODEL_TYPE = "lightgbm"
VariantBuilder = Callable[[pd.DataFrame, Project, TrainingConfig], tuple[pd.DataFrame, np.ndarray]]


def model_settings(config: TrainingConfig) -> dict[str, Any]:
    """The fixed model shared by every comparison: type, notebook parameters and seed."""
    return {
        "type": MODEL_TYPE,
        "params": dict(config.model_types[MODEL_TYPE].stage_a_params),
        "seed": config.seed,
    }


def compare_on_folds(
    project: Project,
    config: TrainingConfig,
    variants: Mapping[str, VariantBuilder],
    *,
    details: bool = False,
) -> list[dict[str, Any]]:
    """Metrics for every development fold x variant.

    With ``details=True`` each row also holds the number of features, the evaluation month's
    fraud count and the model's share of split gain per feature.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    from fraudguard.features.pipeline import UnseenCategoriesAsMissing
    from fraudguard.models.families import build_estimator, predict_scores, threads_only

    frame = load_development_frame(project, months=project.data.splits.train_months)
    months = frame[project.features.time.name].to_numpy()
    params = model_settings(config)["params"]
    results = []
    for number, fold in enumerate(project.data.development_folds, start=1):
        fit_rows = np.isin(months, fold.fit_months)
        eval_rows = np.isin(months, fold.eval_months)
        for variant, build in variants.items():
            features, labels = build(frame, project, config)
            preprocessor = UnseenCategoriesAsMissing().fit(features[fit_rows])
            model = build_estimator(MODEL_TYPE, params, seed=config.seed, threads=config.threads)
            with threads_only(config.threads):
                model.fit(preprocessor.transform(features[fit_rows]), labels[fit_rows])
                scores = predict_scores(
                    MODEL_TYPE, model, preprocessor.transform(features[eval_rows])
                )
            truth = labels[eval_rows]
            primary = recall_at_fpr(truth, scores, config.metrics.max_fpr)
            row: dict[str, Any] = {
                "fold": number,
                "fit_months": list(fold.fit_months),
                "eval_months": list(fold.eval_months),
                "variant": variant,
                "fit_rows": int(fit_rows.sum()),
                "eval_rows": int(eval_rows.sum()),
                "recall_at_fpr": primary.recall,
                "threshold": primary.threshold,
                "achieved_fpr": primary.fpr,
                "roc_auc": float(roc_auc_score(truth, scores)),
                "pr_auc": float(average_precision_score(truth, scores)),
            }
            if details:
                gain = model.booster_.feature_importance(importance_type="gain").astype("float64")
                share = gain / gain.sum() if gain.sum() > 0 else gain
                row["n_features"] = int(features.shape[1])
                row["eval_fraud"] = int(truth.sum())
                row["gain_share"] = {
                    name: float(value) for name, value in zip(features.columns, share, strict=True)
                }
            results.append(row)
    return results
