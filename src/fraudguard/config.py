"""Project configuration: dataset expectations, temporal splits and column specs.

Configuration lives in YAML files under ``configs/`` and is validated with Pydantic when
loaded. Paths in those files are relative to the project root, which is located through the
``FRAUDGUARD_ROOT`` environment variable or by searching upwards from the working directory,
so no machine-specific path appears in code or configuration.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

ROOT_ENV_VAR = "FRAUDGUARD_ROOT"
DATA_CONFIG = Path("configs/data.yaml")
FEATURES_CONFIG = Path("configs/features.yaml")

ColumnKind = Literal["target", "time", "binary", "integer", "float", "categorical"]
NUMERIC_KINDS: frozenset[str] = frozenset({"integer", "float"})
SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test")


class ConfigError(ValueError):
    """A configuration file is missing, malformed or inconsistent."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MissingRule(_Model):
    """How the dataset encodes a missing value in one column."""

    equals: float | None = None
    below: float | None = None

    @model_validator(mode="after")
    def _exactly_one_rule(self) -> MissingRule:
        if (self.equals is None) == (self.below is None):
            raise ValueError("a missing rule needs exactly one of 'equals' or 'below'")
        return self

    def describe(self) -> str:
        """Human-readable form of the rule, e.g. ``value == -1``."""
        if self.equals is not None:
            return f"value == {self.equals:g}"
        return f"value < {self.below:g}"


class ColumnSpec(_Model):
    """One column of the raw dataset, as documented in the BAF datasheet."""

    name: str
    kind: ColumnKind
    description: str
    range: tuple[float, float] | None = None
    missing: MissingRule | None = None
    categories: tuple[str, ...] | None = None
    sensitive: bool = False

    @model_validator(mode="after")
    def _check_consistency(self) -> ColumnSpec:
        if self.kind == "categorical" and not self.categories:
            raise ValueError(f"{self.name}: categorical columns need 'categories'")
        if self.kind != "categorical" and self.categories:
            raise ValueError(f"{self.name}: only categorical columns may list 'categories'")
        if self.kind in NUMERIC_KINDS | {"time"} and self.range is None:
            raise ValueError(f"{self.name}: numeric and time columns need a documented 'range'")
        if self.range is not None and self.range[0] > self.range[1]:
            raise ValueError(f"{self.name}: range minimum exceeds maximum")
        if self.missing is not None and self.kind not in NUMERIC_KINDS:
            raise ValueError(f"{self.name}: missing-value rules apply to numeric columns only")
        return self


class FeatureSpecs(_Model):
    """All columns of the raw dataset, in file order."""

    columns: tuple[ColumnSpec, ...]

    @model_validator(mode="after")
    def _check_columns(self) -> FeatureSpecs:
        names = [column.name for column in self.columns]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate column names: {duplicates}")
        for kind in ("target", "time"):
            count = sum(column.kind == kind for column in self.columns)
            if count != 1:
                raise ValueError(f"expected exactly one '{kind}' column, found {count}")
        return self

    @property
    def names(self) -> list[str]:
        return [column.name for column in self.columns]

    @property
    def target(self) -> ColumnSpec:
        return next(column for column in self.columns if column.kind == "target")

    @property
    def time(self) -> ColumnSpec:
        return next(column for column in self.columns if column.kind == "time")

    @property
    def features(self) -> list[ColumnSpec]:
        """Model input columns: every column except the target and the time column."""
        return [column for column in self.columns if column.kind not in ("target", "time")]

    def get(self, name: str) -> ColumnSpec:
        for column in self.columns:
            if column.name == name:
                return column
        raise KeyError(name)

    def of_kind(self, *kinds: str) -> list[ColumnSpec]:
        return [column for column in self.columns if column.kind in kinds]


class DatasetConfig(_Model):
    name: str
    source_url: str
    raw_path: Path
    processed_path: Path
    sha256: str | None = None
    expected_rows: int
    expected_columns: int
    expected_fraud: int


class SplitConfig(_Model):
    """Months assigned to each split; the order train < validation < test is enforced."""

    train_months: tuple[int, ...]
    validation_months: tuple[int, ...]
    test_months: tuple[int, ...]

    @model_validator(mode="after")
    def _check_temporal_order(self) -> SplitConfig:
        for name in SPLIT_NAMES:
            months = self.months(name)
            if not months:
                raise ValueError(f"{name}_months must not be empty")
            if len(set(months)) != len(months):
                raise ValueError(f"{name}_months contains duplicates")
        if max(self.train_months) >= min(self.validation_months):
            raise ValueError("validation months must come after all training months")
        if max(self.validation_months) >= min(self.test_months):
            raise ValueError("test months must come after all validation months")
        return self

    def months(self, split: str) -> tuple[int, ...]:
        if split == "train":
            return self.train_months
        if split == "validation":
            return self.validation_months
        if split == "test":
            return self.test_months
        raise ValueError(f"unknown split {split!r}; expected one of {SPLIT_NAMES}")

    @property
    def development_months(self) -> tuple[int, ...]:
        """Months that development code may read: training plus validation."""
        return tuple(sorted(self.train_months + self.validation_months))


class DevelopmentFold(_Model):
    """A forward-in-time fold inside the training months."""

    fit_months: tuple[int, ...]
    eval_months: tuple[int, ...]

    @model_validator(mode="after")
    def _check_forward_in_time(self) -> DevelopmentFold:
        if not self.fit_months or not self.eval_months:
            raise ValueError("a development fold needs fit and eval months")
        if max(self.fit_months) >= min(self.eval_months):
            raise ValueError("a development fold must evaluate on months after its fit months")
        return self


class TestLockConfig(_Model):
    """Settings of the procedural safeguard around the final test months."""

    __test__: ClassVar[bool] = False  # not a pytest test class

    unlock_env_var: str
    manifest_path: Path
    access_log_path: Path


class ReportsConfig(_Model):
    data_dir: Path


class FairnessConfig(_Model):
    """Protected attribute and threshold that define the two fairness groups."""

    attribute: str
    threshold: float


class DataConfig(_Model):
    dataset: DatasetConfig
    target: str
    time_column: str
    splits: SplitConfig
    development_folds: tuple[DevelopmentFold, ...]
    test_lock: TestLockConfig
    reports: ReportsConfig
    fairness: FairnessConfig

    @model_validator(mode="after")
    def _check_folds_inside_training(self) -> DataConfig:
        train = set(self.splits.train_months)
        for fold in self.development_folds:
            outside = (set(fold.fit_months) | set(fold.eval_months)) - train
            if outside:
                raise ValueError(
                    f"development folds may only use training months; found {sorted(outside)}"
                )
        return self


@dataclass(frozen=True)
class Project:
    """The resolved project root together with its validated configuration."""

    root: Path
    data: DataConfig
    features: FeatureSpecs

    def path(self, relative: Path | str) -> Path:
        """Resolve a configured path against the project root."""
        candidate = Path(relative)
        return candidate if candidate.is_absolute() else self.root / candidate


def find_project_root(start: Path | None = None) -> Path:
    """Locate the project root from ``FRAUDGUARD_ROOT`` or by searching upwards."""
    env_value = os.environ.get(ROOT_ENV_VAR)
    if env_value:
        root = Path(env_value).expanduser().resolve()
        if not (root / DATA_CONFIG).is_file():
            raise ConfigError(
                f"{ROOT_ENV_VAR} points to {root}, which has no {DATA_CONFIG.as_posix()}"
            )
        return root
    origin = (start or Path.cwd()).resolve()
    for candidate in (origin, *origin.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / DATA_CONFIG).is_file():
            return candidate
    raise ConfigError(
        f"Could not find the project root from {origin}: no parent folder contains "
        f"pyproject.toml and {DATA_CONFIG.as_posix()}. Run inside the repository or set "
        f"{ROOT_ENV_VAR}."
    )


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Missing configuration file: {path}")
    with path.open(encoding="utf-8") as handle:
        content = yaml.safe_load(handle)
    if not isinstance(content, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")
    return content


def _check_cross_references(data: DataConfig, features: FeatureSpecs) -> None:
    if data.target != features.target.name:
        raise ConfigError(
            f"data.yaml target {data.target!r} != features.yaml target {features.target.name!r}"
        )
    if data.time_column != features.time.name:
        raise ConfigError(
            f"data.yaml time_column {data.time_column!r} != features.yaml time column "
            f"{features.time.name!r}"
        )
    if data.dataset.expected_columns != len(features.columns):
        raise ConfigError(
            f"expected_columns={data.dataset.expected_columns} but features.yaml lists "
            f"{len(features.columns)} columns"
        )
    if data.fairness.attribute not in features.names:
        raise ConfigError(f"fairness attribute {data.fairness.attribute!r} is not a column")
    low, high = features.time.range or (float("-inf"), float("inf"))
    configured = set(
        data.splits.train_months + data.splits.validation_months + data.splits.test_months
    )
    if min(configured) < low or max(configured) > high:
        raise ConfigError(f"split months {sorted(configured)} fall outside [{low:g}, {high:g}]")


def load_project(root: Path | None = None) -> Project:
    """Load and validate ``configs/data.yaml`` and ``configs/features.yaml``."""
    resolved = (root or find_project_root()).resolve()
    try:
        data = DataConfig.model_validate(_read_yaml(resolved / DATA_CONFIG))
        features = FeatureSpecs.model_validate(_read_yaml(resolved / FEATURES_CONFIG))
    except ValidationError as exc:
        raise ConfigError(str(exc)) from exc
    _check_cross_references(data, features)
    return Project(root=resolved, data=data, features=features)
