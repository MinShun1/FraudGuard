"""The ten model types of the original notebook, built from configuration.

Hyperparameters come from ``configs/training.yaml``. This module maps a type name and a
parameter dictionary to an estimator and adds the run settings every job shares: the seed, a
fixed thread count, quiet logging and no files written by the libraries.

Library changes since the notebook was written (scikit-learn 1.3, imbalanced-learn 0.11,
XGBoost 1.x) are handled here, without changing any hyperparameter:

- imbalanced-learn renamed ``base_estimator`` to ``estimator``; the decision-tree depth is
  configured as ``estimator_max_depth``.
- XGBoost 2 removed ``use_label_encoder``. The notebook set it to False, which only silenced a
  deprecation warning.
- scikit-learn 1.6 removed AdaBoost's SAMME.R algorithm, the notebook's default; SAMME is now
  the only algorithm.

Every job runs inside :func:`threads_only`, so parallel code uses threads and never starts
worker processes (Phase 2 plan, section 7: one heavy job at a time, in one process). Scores
come from :func:`predict_scores`, which is bit-for-bit reproducible for every type.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import numpy as np

from fraudguard.training_config import MODEL_TYPES

#: scikit-learn forests add up their trees' probabilities from several threads in an order that
#: varies between runs (differences around 1e-16). Tied scores could then split differently, so
#: these types predict on one thread. Their training is deterministic either way.
SINGLE_THREAD_PREDICTION: frozenset[str] = frozenset({"random_forest", "extra_trees"})


def build_estimator(model_type: str, params: Mapping[str, Any], *, seed: int, threads: int) -> Any:
    """A new, unfitted estimator of ``model_type`` with ``params``."""
    kwargs = dict(params)
    if model_type == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(**kwargs, random_state=seed, n_jobs=threads)
    if model_type == "extra_trees":
        from sklearn.ensemble import ExtraTreesClassifier

        return ExtraTreesClassifier(**kwargs, random_state=seed, n_jobs=threads)
    if model_type == "gradient_boosting":
        from sklearn.ensemble import GradientBoostingClassifier

        return GradientBoostingClassifier(**kwargs, random_state=seed)
    if model_type == "adaboost":
        from sklearn.ensemble import AdaBoostClassifier

        return AdaBoostClassifier(**kwargs, random_state=seed)
    if model_type == "logistic_regression":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(**kwargs, random_state=seed)
    if model_type == "knn":
        from sklearn.neighbors import KNeighborsClassifier

        return KNeighborsClassifier(**kwargs, n_jobs=threads)
    if model_type == "balanced_bagging":
        from imblearn.ensemble import BalancedBaggingClassifier
        from sklearn.tree import DecisionTreeClassifier

        depth = kwargs.pop("estimator_max_depth")
        return BalancedBaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=depth),
            **kwargs,
            random_state=seed,
            n_jobs=threads,
        )
    if model_type == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            **kwargs,
            random_seed=seed,
            thread_count=threads,
            verbose=0,
            allow_writing_files=False,
        )
    if model_type == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            **kwargs,
            random_state=seed,
            n_jobs=threads,
            deterministic=True,
            force_row_wise=True,
            verbosity=-1,
        )
    if model_type == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            **kwargs,
            random_state=seed,
            n_jobs=threads,
            tree_method="hist",
            enable_categorical=True,
        )
    raise ValueError(f"unknown model type {model_type!r}; expected one of {MODEL_TYPES}")


def predict_scores(model_type: str, model: Any, features: Any) -> np.ndarray:
    """Fraud probability for each row, identical bit for bit across runs."""
    if model_type in SINGLE_THREAD_PREDICTION:
        threads = model.n_jobs
        model.set_params(n_jobs=1)
        try:
            return np.asarray(model.predict_proba(features)[:, 1])
        finally:
            model.set_params(n_jobs=threads)
    if model_type == "lightgbm" and not hasattr(features, "columns"):
        # LightGBM 4.6 reports made-up feature names (Column_0, ...) after fitting on an array,
        # so scikit-learn's name check warns on every array prediction. Fit and prediction
        # both take the preprocessor's array output, so the column order is the same; only
        # that one message is silenced.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="X does not have valid feature names", category=UserWarning
            )
            return np.asarray(model.predict_proba(features)[:, 1])
    return np.asarray(model.predict_proba(features)[:, 1])


def accepts_sample_weight(model_type: str) -> bool:
    """Whether the type's ``fit`` takes per-row weights (KNN and BalancedBagging do not)."""
    return model_type not in {"knn", "balanced_bagging"}


@contextmanager
def threads_only(threads: int) -> Iterator[None]:
    """Run joblib-parallel code on threads and cap the BLAS/OpenMP thread pools.

    Inside this context no estimator starts worker processes, so the whole job stays in one
    process whose memory the monitor can measure, and thread counts stay fixed.
    """
    from joblib import parallel_config
    from threadpoolctl import threadpool_limits

    with parallel_config(backend="threading", n_jobs=threads), threadpool_limits(limits=threads):
        yield
