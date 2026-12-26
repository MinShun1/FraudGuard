"""Fold-safe feature preprocessing for every model type and training strategy.

Every preprocessor is fitted on a fold's fit rows only and then applied unchanged to any other
rows (evaluation month, validation month, test months). Recipes (Phase 2 plan, sections 1.2 and
3; protocol amendment A1.5):

- ``native`` (CatBoost, LightGBM, XGBoost in Stage A, S2 and S3): missing codes are NaN, which
  the libraries handle; categories keep the configured category list; a category not seen in the
  fit rows becomes missing.
- ``impute_onehot`` and ``impute_onehot_scale`` (the other types in Stage A, S2 and S3): median
  filling with "was missing" flags, one-hot categories (an unseen category gives all zeros, the
  same as missing), and RobustScaler for logistic regression and KNN.
- ``target_onehot_robust`` (S1 and the legacy reference): the notebook's recipe on raw missing
  codes: target encoding for four columns, one-hot for ``source``, RobustScaler on everything.
  An unseen or missing category gets the encoder's prior, so the two are treated alike.

Which recipe and which missing-code handling a job uses follows from its model type and
strategy (:func:`recipe_for`); nothing here is chosen by looking at results.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from fraudguard.config import Project
from fraudguard.data.lean import to_lean_dtypes
from fraudguard.training_config import TrainingConfig

RECIPES: tuple[str, ...] = (
    "native",
    "impute_onehot",
    "impute_onehot_scale",
    "target_onehot_robust",
)
#: Strategies whose models see raw missing codes (the notebook's recipe).
RAW_CODE_STRATEGIES: frozenset[str] = frozenset({"s1", "legacy"})
STRATEGIES: tuple[str, ...] = ("stage_a", "s1", "s2", "s3", "legacy")

#: Pre-registered pipeline step counts for the tie rule's simplicity step (protocol A1.10):
#: every data operation between a raw application and the model, at fit or prediction time.
#: The lean data types and the model itself are common to all pipelines and not counted; class
#: weights are a model setting, not a step.
RECIPE_STEPS: dict[str, int] = {
    "native": 2,  # missing codes to NaN; unseen categories to missing
    "impute_onehot": 3,  # missing codes to NaN; median filling with flags; one-hot
    "impute_onehot_scale": 4,  # the same, plus RobustScaler
    "target_onehot_robust": 3,  # target encoding; one-hot; RobustScaler (raw codes kept)
}
STRATEGY_STEPS: dict[str, int] = {
    "stage_a": 1,  # the Stage A sample
    "s1": 1,  # undersampling
    "s2": 0,
    "s3": 2,  # undersampling; prior correction
    "legacy": 2,  # undersampling; SMOTE
}
#: Strategies that add synthetic rows (ranked less simple before any step count).
SYNTHETIC_OVERSAMPLING: frozenset[str] = frozenset({"legacy"})


def feature_columns(project: Project, config: TrainingConfig) -> list[str]:
    """Model input columns: every column except the target, excluded and dropped columns."""
    excluded = {
        project.features.target.name,
        *config.data.excluded_columns,
        *config.data.dropped_features,
    }
    return [name for name in project.features.names if name not in excluded]


def categorical_columns(project: Project, columns: list[str]) -> list[str]:
    kinds = {spec.name: spec.kind for spec in project.features.columns}
    return [name for name in columns if kinds.get(name) == "categorical"]


def model_inputs(
    frame: pd.DataFrame, project: Project, config: TrainingConfig, *, missing_codes: str
) -> tuple[pd.DataFrame, np.ndarray]:
    """Lean feature frame and labels; ``missing_codes`` is ``"mapped"`` (NaN) or ``"raw"``."""
    if missing_codes not in ("mapped", "raw"):
        raise ValueError("missing_codes must be 'mapped' or 'raw'")
    lean = to_lean_dtypes(frame, project.features, map_missing=missing_codes == "mapped")
    labels = lean[project.features.target.name].to_numpy(dtype=np.int8)
    return lean[feature_columns(project, config)], labels


def recipe_for(model_type: str, strategy: str, config: TrainingConfig) -> tuple[str, str]:
    """``(missing_codes, recipe)`` for a model type trained under a strategy."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")
    if strategy in RAW_CODE_STRATEGIES:
        return "raw", "target_onehot_robust"
    return "mapped", config.model_types[model_type].preprocessing


def pipeline_steps(model_type: str, strategy: str, config: TrainingConfig) -> int:
    """Pre-registered step count of a pipeline (lower is simpler; protocol A1.10)."""
    _, recipe = recipe_for(model_type, strategy, config)
    return RECIPE_STEPS[recipe] + STRATEGY_STEPS[strategy]


class UnseenCategoriesAsMissing(TransformerMixin, BaseEstimator):
    """Native-model preprocessing: categories absent from the fit rows become missing."""

    def fit(self, features: pd.DataFrame, labels: Any = None) -> UnseenCategoriesAsMissing:
        self.columns_ = list(features.columns)
        self.categorical_ = [
            name
            for name in features.columns
            if isinstance(features[name].dtype, pd.CategoricalDtype)
        ]
        self.seen_ = {
            name: sorted(features[name].dropna().astype("object").unique().tolist())
            for name in self.categorical_
        }
        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        if list(features.columns) != self.columns_:
            raise ValueError("columns differ from the ones seen when fitting")
        result = features.copy()
        for name in self.categorical_:
            column = result[name]
            unseen = column.notna() & ~column.isin(self.seen_[name])
            if unseen.any():
                result[name] = column.mask(unseen)
        return result


def categories_as_text(features: pd.DataFrame) -> pd.DataFrame:
    """Categorical columns as plain strings (category-encoders' expected input)."""
    return features.astype("object")


def build_preprocessor(
    recipe: str,
    columns: list[str],
    categorical: list[str],
    *,
    target_encoded: tuple[str, ...] = (),
    one_hot: tuple[str, ...] = (),
) -> Any:
    """A new, unfitted preprocessor for ``recipe`` over ``columns``."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

    numeric = [name for name in columns if name not in categorical]
    if recipe == "native":
        return UnseenCategoriesAsMissing()
    if recipe in ("impute_onehot", "impute_onehot_scale"):
        steps: list[Any] = [SimpleImputer(strategy="median", add_indicator=True)]
        if recipe == "impute_onehot_scale":
            steps.append(RobustScaler())
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        return ColumnTransformer(
            [("numeric", make_pipeline(*steps), numeric), ("categorical", encoder, categorical)],
            sparse_threshold=0.0,
        )
    if recipe == "target_onehot_robust":
        from category_encoders import TargetEncoder

        if set(target_encoded) | set(one_hot) != set(categorical) or set(target_encoded) & set(
            one_hot
        ):
            raise ValueError("target_encoded and one_hot must split the categorical columns")
        # Column order as in the notebook: numeric columns, then target-encoded, then one-hot.
        return make_pipeline(
            ColumnTransformer(
                [
                    ("numeric", "passthrough", numeric),
                    (
                        "target",
                        make_pipeline(
                            FunctionTransformer(categories_as_text, feature_names_out="one-to-one"),
                            TargetEncoder(),
                        ),
                        list(target_encoded),
                    ),
                    (
                        "one_hot",
                        OneHotEncoder(
                            handle_unknown="ignore", sparse_output=False, dtype=np.float32
                        ),
                        list(one_hot),
                    ),
                ],
                sparse_threshold=0.0,
            ),
            RobustScaler(),
        )
    raise ValueError(f"unknown recipe {recipe!r}; expected one of {RECIPES}")


def preprocessor_for(
    model_type: str, strategy: str, project: Project, config: TrainingConfig
) -> tuple[str, Any]:
    """``(missing_codes, unfitted preprocessor)`` for a model type under a strategy."""
    missing_codes, recipe = recipe_for(model_type, strategy, config)
    columns = feature_columns(project, config)
    encoding = (
        config.legacy_reference if strategy == "legacy" else config.strategies.s1_original_corrected
    )
    return missing_codes, build_preprocessor(
        recipe,
        columns,
        categorical_columns(project, columns),
        target_encoded=encoding.target_encoded_columns,
        one_hot=encoding.one_hot_columns,
    )
