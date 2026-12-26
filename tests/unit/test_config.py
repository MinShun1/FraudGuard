from __future__ import annotations

import pytest
from pydantic import ValidationError

from fraudguard.config import (
    ColumnSpec,
    ConfigError,
    DevelopmentFold,
    MissingRule,
    Project,
    SplitConfig,
    find_project_root,
)


def test_project_configuration_loads(project: Project) -> None:
    assert len(project.features.columns) == 32
    assert project.features.target.name == "fraud_bool"
    assert project.features.time.name == "month"
    assert len(project.features.features) == 30


def test_splits_follow_the_preregistered_protocol(project: Project) -> None:
    splits = project.data.splits
    assert splits.train_months == (0, 1, 2, 3, 4)
    assert splits.validation_months == (5,)
    assert splits.test_months == (6, 7)
    assert splits.development_months == (0, 1, 2, 3, 4, 5)


def test_development_folds_stay_inside_training_months(project: Project) -> None:
    train = set(project.data.splits.train_months)
    for fold in project.data.development_folds:
        assert set(fold.fit_months) | set(fold.eval_months) <= train
        assert max(fold.fit_months) < min(fold.eval_months)


def test_column_specs_are_internally_consistent(project: Project) -> None:
    for spec in project.features.columns:
        if spec.kind == "categorical":
            assert spec.categories
        if spec.kind in ("integer", "float", "time"):
            assert spec.range is not None
    coded = {spec.name for spec in project.features.columns if spec.missing}
    assert coded == {
        "prev_address_months_count",
        "current_address_months_count",
        "intended_balcon_amount",
        "bank_months_count",
        "session_length_in_minutes",
        "device_distinct_emails_8w",
    }


def test_fairness_attribute_is_a_sensitive_column(project: Project) -> None:
    attribute = project.data.fairness.attribute
    assert project.features.get(attribute).sensitive


@pytest.mark.parametrize(
    ("train", "validation", "test"),
    [
        ((0, 1, 2), (2,), (3,)),  # overlap between train and validation
        ((0, 1), (3,), (2,)),  # test before validation
        ((), (1,), (2,)),  # empty training months
    ],
)
def test_split_config_rejects_invalid_orders(train, validation, test) -> None:
    with pytest.raises(ValidationError):
        SplitConfig(train_months=train, validation_months=validation, test_months=test)


def test_development_fold_must_move_forward_in_time() -> None:
    with pytest.raises(ValidationError):
        DevelopmentFold(fit_months=(2, 3), eval_months=(1,))


def test_missing_rule_needs_exactly_one_condition() -> None:
    with pytest.raises(ValidationError):
        MissingRule()
    with pytest.raises(ValidationError):
        MissingRule(equals=-1, below=0)
    assert MissingRule(equals=-1).describe() == "value == -1"
    assert MissingRule(below=0).describe() == "value < 0"


def test_categorical_spec_requires_categories() -> None:
    with pytest.raises(ValidationError):
        ColumnSpec(name="device_os", kind="categorical", description="x")


def test_root_from_environment_variable(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("FRAUDGUARD_ROOT", str(tmp_path))
    with pytest.raises(ConfigError):
        find_project_root()
