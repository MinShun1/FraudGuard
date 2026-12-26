"""Fold-safe preprocessing: recipes, fit-rows-only fitting, unseen categories, S1 and SMOTE."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraudguard.config import Project
from fraudguard.features.pipeline import (
    SYNTHETIC_OVERSAMPLING,
    UnseenCategoriesAsMissing,
    build_preprocessor,
    categorical_columns,
    feature_columns,
    model_inputs,
    pipeline_steps,
    preprocessor_for,
    recipe_for,
)
from fraudguard.features.sampling import undersample
from fraudguard.training_config import (
    MODEL_TYPES,
    NATIVE_TYPES,
    TrainingConfig,
    load_training_config,
)


@pytest.fixture(scope="module")
def config(project: Project) -> TrainingConfig:
    return load_training_config(project)


def _fit_rows(applications: pd.DataFrame) -> np.ndarray:
    return applications["month"].to_numpy() <= 3


def test_model_features_exclude_the_target_month_and_constant_column(project, config) -> None:
    columns = feature_columns(project, config)
    assert len(columns) == 29
    assert not {"fraud_bool", "month", "device_fraud_count"} & set(columns)


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_recipe_follows_the_model_type_and_strategy(config, model_type: str) -> None:
    for strategy in ("stage_a", "s2", "s3"):
        missing_codes, recipe = recipe_for(model_type, strategy, config)
        assert missing_codes == "mapped"
        assert (recipe == "native") == (model_type in NATIVE_TYPES)
    for strategy in ("s1", "legacy"):
        assert recipe_for(model_type, strategy, config) == ("raw", "target_onehot_robust")


@pytest.mark.parametrize(
    ("model_type", "strategy", "steps"),
    [
        ("lightgbm", "s2", 2),
        ("lightgbm", "s3", 4),
        ("lightgbm", "s1", 4),
        ("random_forest", "s2", 3),
        ("logistic_regression", "s2", 4),
        ("random_forest", "s3", 5),
        ("catboost", "legacy", 5),
    ],
)
def test_pre_registered_pipeline_steps(config, model_type: str, strategy: str, steps: int):
    assert pipeline_steps(model_type, strategy, config) == steps


def test_every_type_and_strategy_has_a_step_count(config) -> None:
    for model_type in MODEL_TYPES:
        for strategy in ("stage_a", "s1", "s2", "s3", "legacy"):
            assert pipeline_steps(model_type, strategy, config) >= 2
    assert {"legacy"} == SYNTHETIC_OVERSAMPLING


def test_unknown_strategy_or_recipe_is_refused(project, config) -> None:
    with pytest.raises(ValueError, match="unknown strategy"):
        recipe_for("knn", "s4", config)
    with pytest.raises(ValueError, match="unknown recipe"):
        build_preprocessor("smote", [], [])


def test_native_preprocessing_treats_unseen_categories_as_missing(project, config, applications):
    features, _ = model_inputs(applications, project, config, missing_codes="mapped")
    preprocessor = UnseenCategoriesAsMissing().fit(features[features["device_os"] != "x11"])
    result = preprocessor.transform(features)
    unseen = features["device_os"] == "x11"
    assert unseen.any()
    assert result.loc[unseen, "device_os"].isna().all()
    assert (result.loc[~unseen, "device_os"] == features.loc[~unseen, "device_os"]).all()
    assert isinstance(result["device_os"].dtype, pd.CategoricalDtype)
    with pytest.raises(ValueError, match="columns differ"):
        preprocessor.transform(features.drop(columns=["device_os"]))


@pytest.mark.parametrize("recipe", ["impute_onehot", "impute_onehot_scale"])
def test_imputation_is_learned_from_fit_rows_only(project, config, applications, recipe) -> None:
    features, _ = model_inputs(applications, project, config, missing_codes="mapped")
    columns = list(features.columns)
    categorical = categorical_columns(project, columns)
    numeric = [name for name in columns if name not in categorical]
    fit = features[_fit_rows(applications)]
    preprocessor = build_preprocessor(recipe, columns, categorical).fit(fit)
    imputer = preprocessor.named_transformers_["numeric"][0]
    np.testing.assert_allclose(
        imputer.statistics_, np.nanmedian(fit[numeric].to_numpy("float64"), axis=0), rtol=1e-6
    )
    # Transforming other rows never changes what was learned.
    before = imputer.statistics_.copy()
    preprocessor.transform(features[~_fit_rows(applications)])
    np.testing.assert_array_equal(imputer.statistics_, before)


def test_unseen_one_hot_category_gives_all_zeros(project, config, applications) -> None:
    features, _ = model_inputs(applications, project, config, missing_codes="mapped")
    columns = list(features.columns)
    categorical = categorical_columns(project, columns)
    fit = features[features["device_os"] != "x11"]
    preprocessor = build_preprocessor("impute_onehot", columns, categorical).fit(fit)
    names = list(preprocessor.get_feature_names_out())
    device_columns = [
        i for i, name in enumerate(names) if name.startswith("categorical__device_os")
    ]
    output = preprocessor.transform(features[features["device_os"] == "x11"])
    assert np.all(output[:, device_columns] == 0)


def test_target_encoding_is_learned_from_fit_rows_only(project, config, applications) -> None:
    from category_encoders import TargetEncoder

    features, labels = model_inputs(applications, project, config, missing_codes="raw")
    fit_rows = _fit_rows(applications)
    _, preprocessor = preprocessor_for("catboost", "s1", project, config)
    preprocessor.fit(features[fit_rows], labels[fit_rows])
    learned = preprocessor[0].named_transformers_["target"][-1]
    target_columns = list(config.strategies.s1_original_corrected.target_encoded_columns)
    reference = TargetEncoder().fit(
        features.loc[fit_rows, target_columns].astype("object"), labels[fit_rows]
    )
    sample = features.loc[~fit_rows, target_columns].astype("object")
    pd.testing.assert_frame_equal(learned.transform(sample), reference.transform(sample))


def test_unseen_target_encoded_category_is_treated_as_missing(project, config, applications):
    features, labels = model_inputs(applications, project, config, missing_codes="raw")
    seen = features["payment_type"] != "AE"
    _, preprocessor = preprocessor_for("catboost", "s1", project, config)
    preprocessor.fit(features[seen], labels[seen])
    rows = features[~seen].iloc[:1].copy()
    missing = rows.copy()
    missing["payment_type"] = np.nan
    encode = preprocessor[0]
    np.testing.assert_allclose(encode.transform(rows), encode.transform(missing))


def test_s1_adds_no_rows(project, config, applications) -> None:
    features, labels = model_inputs(applications, project, config, missing_codes="raw")
    chosen = undersample(np.arange(len(labels)), labels, legitimate_per_fraud=2, seed=42)
    _, preprocessor = preprocessor_for("lightgbm", "s1", project, config)
    output = preprocessor.fit_transform(features.iloc[chosen], labels[chosen])
    assert output.shape[0] == len(chosen) == 3 * int(labels.sum())
    assert config.strategies.s1_original_corrected.smote is False


def test_ordinary_smote_on_encoded_rows_creates_impossible_applications(
    project, config, applications
) -> None:
    """Why the legacy reference is labelled invalid: SMOTE interpolates encoded values."""
    from imblearn.over_sampling import SMOTE

    features, labels = model_inputs(applications, project, config, missing_codes="raw")
    chosen = undersample(np.arange(len(labels)), labels, legitimate_per_fraud=2, seed=42)
    _, preprocessor = preprocessor_for("catboost", "legacy", project, config)
    encoded = preprocessor.fit_transform(features.iloc[chosen], labels[chosen])
    resampled, _ = SMOTE(random_state=42).fit_resample(encoded, labels[chosen])
    synthetic = preprocessor[-1].inverse_transform(resampled[len(chosen) :])  # undo the scaler
    names = [name.split("__", 1)[1] for name in preprocessor[0].get_feature_names_out()]
    column = {name: index for index, name in enumerate(names)}

    def fractional(values: np.ndarray) -> bool:
        return bool(np.any(np.abs(values - np.round(values)) > 1e-6))

    # A one-hot category, a yes/no column and a whole-number count all get fractional values,
    assert fractional(synthetic[:, column["source_INTERNET"]])
    assert fractional(synthetic[:, column["email_is_free"]])
    assert fractional(synthetic[:, column["customer_age"]])
    # and a -1 missing code is blended with real values into numbers that mean nothing.
    bank = synthetic[:, column["bank_months_count"]]
    assert np.any((bank > -1) & (bank < 0))
