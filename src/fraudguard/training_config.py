"""Phase 2 training and decision-policy configuration.

``configs/training.yaml`` and ``configs/policy.yaml`` are pre-registered under protocol
amendment A1. They are validated when loaded, and the validators enforce the design rules the
project owner approved (Phase 2 plan, revision 5), so a configuration that breaks one is
rejected before anything runs:

- strategy S1 uses no SMOTE; strategy S3 uses no class weights, so corrections cannot stack;
- tuning never prunes a trial on one fold, runs one trial at a time, needs at least 10 trials
  and stops boosting early only on ROC-AUC (a rank-based metric);
- Stage C refits the finalists on the full training months;
- the legacy reference is never a candidate;
- the memory policy is "stop and ask": nothing is reduced or skipped automatically;
- the policy is fitted on out-of-fold calibrated probabilities only;
- every decision-policy assumption is labelled as simulated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from fraudguard.config import ConfigError, Project

TRAINING_CONFIG = Path("configs/training.yaml")
POLICY_CONFIG = Path("configs/policy.yaml")

#: The ten model types of the original notebook (cell 23), in the notebook's terms.
MODEL_TYPES: tuple[str, ...] = (
    "random_forest",
    "extra_trees",
    "gradient_boosting",
    "adaboost",
    "logistic_regression",
    "knn",
    "balanced_bagging",
    "catboost",
    "lightgbm",
    "xgboost",
)
#: Types with built-in handling of categories and missing values (used by S2 and S3).
NATIVE_TYPES: frozenset[str] = frozenset({"catboost", "lightgbm", "xgboost"})
MIN_TRIALS_APPROVED = 10
ASSUMPTION_NAMES: tuple[str, ...] = (
    "cost_missed_fraud",
    "cost_review",
    "cost_declined_legitimate",
    "review_effectiveness",
    "review_capacity",
)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- training.yaml


class ParamSpec(_Model):
    """One dimension of a hyperparameter search space."""

    type: Literal["int", "float", "categorical"]
    low: float | None = None
    high: float | None = None
    log: bool = False
    choices: tuple[Any, ...] | None = None

    @model_validator(mode="after")
    def _check(self) -> ParamSpec:
        if self.type == "categorical":
            if not self.choices or self.low is not None or self.high is not None or self.log:
                raise ValueError("categorical parameters take 'choices' only")
            if len({repr(choice) for choice in self.choices}) != len(self.choices):
                raise ValueError("categorical choices must be unique")
            return self
        if self.choices is not None:
            raise ValueError("numeric parameters take 'low' and 'high', not 'choices'")
        if self.low is None or self.high is None or not self.low < self.high:
            raise ValueError("numeric parameters need low < high")
        if self.log and self.low <= 0:
            raise ValueError("a log-scaled parameter needs low > 0")
        if self.type == "int" and not (
            float(self.low).is_integer() and float(self.high).is_integer()
        ):
            raise ValueError("integer parameters need integer bounds")
        return self

    def contains(self, value: Any) -> bool:
        """Whether ``value`` lies in this dimension."""
        if self.type == "categorical":
            return value in (self.choices or ())
        if isinstance(value, bool) or not isinstance(value, int | float):
            return False
        if self.type == "int" and not float(value).is_integer():
            return False
        assert self.low is not None and self.high is not None
        return self.low <= value <= self.high


class ModelTypeConfig(_Model):
    """One of the notebook's model types: its original settings and its search space."""

    notebook_name: str
    preprocessing: Literal["native", "impute_onehot", "impute_onehot_scale"]
    stage_a_params: dict[str, Any]
    tuning_fixed: dict[str, Any]
    search_space: dict[str, ParamSpec]
    worst_case_params: dict[str, Any]

    @model_validator(mode="after")
    def _check(self) -> ModelTypeConfig:
        if not self.search_space:
            raise ValueError("search_space must not be empty")
        both = sorted(set(self.tuning_fixed) & set(self.search_space))
        if both:
            raise ValueError(f"parameters both fixed and searched: {both}")
        expected = set(self.tuning_fixed) | set(self.search_space)
        if set(self.worst_case_params) != expected:
            missing = sorted(expected - set(self.worst_case_params))
            extra = sorted(set(self.worst_case_params) - expected)
            raise ValueError(
                f"worst_case_params must set every fixed and searched parameter and nothing "
                f"else (missing {missing}, extra {extra})"
            )
        for name, value in self.tuning_fixed.items():
            if self.worst_case_params[name] != value:
                raise ValueError(f"worst_case_params.{name} must equal the fixed value {value!r}")
        for name, spec in self.search_space.items():
            if not spec.contains(self.worst_case_params[name]):
                raise ValueError(f"worst_case_params.{name} lies outside its search space")
        return self


class TrainingDataConfig(_Model):
    excluded_columns: tuple[str, ...]
    dropped_features: tuple[str, ...]


class BootstrapConfig(_Model):
    resamples: int
    confidence: float
    stratified: bool
    seed: int

    @model_validator(mode="after")
    def _check(self) -> BootstrapConfig:
        if self.resamples < 100:
            raise ValueError("bootstrap needs at least 100 resamples")
        if not 0 < self.confidence < 1:
            raise ValueError("confidence must lie in (0, 1)")
        if not self.stratified:
            raise ValueError(
                "the approved bootstrap resamples fraud and legitimate rows separately"
            )
        return self


class MetricsConfig(_Model):
    primary: Literal["recall_at_fpr"]
    max_fpr: float
    tie_rule: tuple[str, ...]
    bootstrap: BootstrapConfig

    @model_validator(mode="after")
    def _check(self) -> MetricsConfig:
        if not 0 < self.max_fpr < 1:
            raise ValueError("max_fpr must lie in (0, 1)")
        if not self.tie_rule or self.tie_rule[0] != "paired_bootstrap_interval":
            raise ValueError("the tie rule starts with the paired bootstrap interval")
        return self


class StageASampleConfig(_Model):
    legitimate_fraction: float
    seed: int

    @field_validator("legitimate_fraction")
    @classmethod
    def _fraction(cls, value: float) -> float:
        if not 0 < value <= 1:
            raise ValueError("legitimate_fraction must lie in (0, 1]")
        return value


class StabilityCheckConfig(_Model):
    top_k: int
    fold: int
    on_shortlist_change: Literal["stop_and_ask"]


class StageAConfig(_Model):
    sample: StageASampleConfig
    evaluation_months_sampled: bool
    missing_codes: Literal["mapped"]
    shortlist_size: int
    stability_check: StabilityCheckConfig

    @model_validator(mode="after")
    def _check(self) -> StageAConfig:
        if self.evaluation_months_sampled:
            raise ValueError("evaluation months are used in full and never sampled")
        if not 1 <= self.shortlist_size <= self.stability_check.top_k:
            raise ValueError("need 1 <= shortlist_size <= stability_check.top_k")
        return self


class S1Config(_Model):
    """Original recipe, corrected: no SMOTE (decision A)."""

    description: str
    legitimate_per_fraud: int
    smote: bool
    missing_codes: Literal["raw"]
    categoricals: Literal["target_and_onehot"]
    target_encoded_columns: tuple[str, ...]
    one_hot_columns: tuple[str, ...]
    scaling: Literal["robust"]
    fraud_class_weights: tuple[float, ...]

    @model_validator(mode="after")
    def _check(self) -> S1Config:
        if self.smote:
            raise ValueError(
                "strategy S1 must not use SMOTE: ordinary SMOTE on encoded data creates invalid "
                "rows (protocol A1, decision A); it is kept only in the legacy reference"
            )
        if self.legitimate_per_fraud < 1:
            raise ValueError("legitimate_per_fraud must be at least 1")
        if not self.fraud_class_weights or min(self.fraud_class_weights) <= 0:
            raise ValueError("fraud_class_weights must be positive")
        return self


class S2Config(_Model):
    description: str
    missing_codes: Literal["mapped"]
    categoricals: Literal["native_or_onehot"]
    class_weighting_options: tuple[Literal["none", "balanced", "sqrt_balanced"], ...]

    @field_validator("class_weighting_options")
    @classmethod
    def _options(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value or len(set(value)) != len(value):
            raise ValueError("class_weighting_options must be non-empty and unique")
        return value


class S3Config(_Model):
    """Undersampling with prior correction; undersampling is its only rebalancing."""

    description: str
    missing_codes: Literal["mapped"]
    categoricals: Literal["native_or_onehot"]
    legitimate_per_fraud_options: tuple[int, ...]
    class_weighting: str
    prior_correction: Literal["log_beta"]
    output_label: str

    @model_validator(mode="after")
    def _check(self) -> S3Config:
        if self.class_weighting != "none":
            raise ValueError(
                "strategy S3 must not use class weights: its prior correction assumes "
                "undersampling is the only rebalancing, so two corrections would stack"
            )
        options = self.legitimate_per_fraud_options
        if not options or min(options) < 1 or len(set(options)) != len(options):
            raise ValueError("legitimate_per_fraud_options must be unique positive integers")
        if "uncalibrated" not in self.output_label:
            raise ValueError("S3 output must be labelled as uncalibrated")
        return self


class StrategiesConfig(_Model):
    s1_original_corrected: S1Config
    s2_full_data: S2Config
    s3_undersampled_corrected: S3Config


class LegacyReferenceConfig(_Model):
    """The original recipe with its invalid SMOTE step, kept only as a labelled reference."""

    label: str
    candidate: bool
    model_type: Literal["catboost"]
    params: dict[str, Any]
    legitimate_per_fraud: int
    smote: bool
    smote_seed: int
    missing_codes: Literal["raw"]
    categoricals: Literal["target_and_onehot"]
    target_encoded_columns: tuple[str, ...]
    one_hot_columns: tuple[str, ...]
    scaling: Literal["robust"]
    notebook_thresholds: tuple[float, ...]

    @model_validator(mode="after")
    def _check(self) -> LegacyReferenceConfig:
        if self.candidate:
            raise ValueError("the legacy reference is never a candidate")
        if "invalid" not in self.label.lower():
            raise ValueError("the legacy reference label must state that it is invalid")
        if not self.smote:
            raise ValueError("the legacy reference keeps the original SMOTE step")
        return self


class EarlyStoppingConfig(_Model):
    applies_to: tuple[str, ...]
    metric: str
    data: Literal["fold_evaluation_month"]
    patience: int

    @model_validator(mode="after")
    def _check(self) -> EarlyStoppingConfig:
        if self.metric != "roc_auc":
            raise ValueError(
                "early stopping must use ROC-AUC: every selection step is rank-based, so a "
                "constant shift of log-odds (the S3 prior correction) cannot affect selection"
            )
        unknown = sorted(set(self.applies_to) - NATIVE_TYPES)
        if unknown:
            raise ValueError(f"early stopping applies to boosting libraries only, not {unknown}")
        if self.patience < 1:
            raise ValueError("patience must be at least 1")
        return self


class TuningConfig(_Model):
    sampler: Literal["tpe"]
    seed: int
    pruning: bool
    max_trials: int
    min_trials: int
    time_limit_minutes: float
    min_trials_policy: Literal["extend_time_limit"]
    n_jobs: int
    objective: Literal["mean_recall_at_fpr_over_folds"]
    early_stopping: EarlyStoppingConfig

    @model_validator(mode="after")
    def _check(self) -> TuningConfig:
        if self.pruning:
            raise ValueError(
                "pruning is not allowed: every trial must complete both folds before it is "
                "scored (no elimination on one fold's result)"
            )
        if self.n_jobs != 1:
            raise ValueError("trials run one at a time (n_jobs = 1)")
        if self.min_trials < MIN_TRIALS_APPROVED:
            raise ValueError(f"at least {MIN_TRIALS_APPROVED} trials per search were approved")
        if self.max_trials < self.min_trials:
            raise ValueError("max_trials must be at least min_trials")
        if self.time_limit_minutes <= 0:
            raise ValueError("time_limit_minutes must be positive")
        return self


class LatencyConfig(_Model):
    """How inference latency is measured for model metadata and the tie rule (A1.10)."""

    rows: int
    repeats: int
    warmup: int
    seed: int

    @model_validator(mode="after")
    def _check(self) -> LatencyConfig:
        if self.rows < 100:
            raise ValueError("latency needs at least 100 rows")
        if self.repeats < 3 or self.repeats % 2 == 0:
            raise ValueError("latency repeats must be an odd number of at least 3 (a median)")
        if self.warmup < 0:
            raise ValueError("warmup must not be negative")
        return self


class StageBCheckpointConfig(_Model):
    """Owner's time gate before Stage B (decision of 2026-12-21, after M1)."""

    report_after: Literal["stability_check"]
    max_estimated_hours: float
    on_exceed: str

    @model_validator(mode="after")
    def _check(self) -> StageBCheckpointConfig:
        if self.on_exceed != "stop_and_ask":
            raise ValueError(
                "above the Stage B time estimate limit, work stops and the owner decides"
            )
        if self.max_estimated_hours <= 0:
            raise ValueError("max_estimated_hours must be positive")
        return self


class StageCConfig(_Model):
    finalists: int
    training_data: str
    iteration_rule: Literal["mean_best_iteration_over_folds"]

    @field_validator("training_data")
    @classmethod
    def _full(cls, value: str) -> str:
        if value != "full_training_months":
            raise ValueError(
                "Stage C finalists always use the full prescribed training data (months 0-4)"
            )
        return value


class CalibrationConfig(_Model):
    method: Literal["platt"]
    penalty: Literal["none"]
    input: Literal["raw_log_odds"]
    folds: int
    seed: int
    policy_fitting_uses: str

    @model_validator(mode="after")
    def _check(self) -> CalibrationConfig:
        if self.folds < 2:
            raise ValueError("cross-fitting needs at least 2 folds")
        if self.policy_fitting_uses != "out_of_fold":
            raise ValueError("the capacity price is fitted on out-of-fold probabilities only")
        return self


class D1Config(_Model):
    month: int
    split: Literal["halves"]
    in_sample_group: Literal["fitted_original_rows_only"]
    holdout_group: Literal["all_of_b"]
    main_metrics: tuple[Literal["roc_auc", "recall_at_fpr"], ...]


class D2Config(_Model):
    month: int
    split: Literal["halves"]
    threshold_rules: tuple[str, ...]
    unattainable: Literal["report_not_attainable"]


class D3Config(_Model):
    undersampled_fraud_share: float

    @field_validator("undersampled_fraud_share")
    @classmethod
    def _share(cls, value: float) -> float:
        if not 0 < value < 1:
            raise ValueError("undersampled_fraud_share must lie in (0, 1)")
        return value


class LeakageDiagnosticConfig(_Model):
    label: str
    recipe: Literal["legacy_reference"]
    months: tuple[int, ...]
    split_seeds: tuple[int, ...]
    bootstrap: Literal["two_sample_stratified"]
    d1: D1Config
    d2: D2Config
    d3: D3Config

    @model_validator(mode="after")
    def _check(self) -> LeakageDiagnosticConfig:
        if "diagnostic" not in self.label.lower():
            raise ValueError("the leakage diagnostic must be labelled as a diagnostic")
        if not self.split_seeds or len(set(self.split_seeds)) != len(self.split_seeds):
            raise ValueError("split_seeds must be non-empty and unique")
        if self.d1.month not in self.months or self.d2.month not in self.months:
            raise ValueError("the D1 and D2 months must be among the diagnostic months")
        if self.d1.month == self.d2.month:
            raise ValueError("D1 and D2 use different months")
        return self


class ResourcesConfig(_Model):
    memory_margin_gb: float
    memory_cap_gb: float
    min_available_gb: float
    watchdog_tolerance_gb: float
    projection_safety_factor: float
    sample_interval_seconds: float
    max_parallel_jobs: int
    on_budget_exceeded: str
    sklearn_working_memory_mb: int

    @model_validator(mode="after")
    def _check(self) -> ResourcesConfig:
        if self.on_budget_exceeded != "stop_and_ask":
            raise ValueError(
                "the approved memory policy is stop_and_ask: no sample is reduced and no job "
                "is skipped automatically"
            )
        if self.max_parallel_jobs != 1:
            raise ValueError("heavy jobs run one at a time (max_parallel_jobs = 1)")
        if min(self.memory_margin_gb, self.min_available_gb, self.watchdog_tolerance_gb) < 0:
            raise ValueError("memory settings must not be negative")
        if self.memory_cap_gb <= 0 or self.sample_interval_seconds <= 0:
            raise ValueError("memory_cap_gb and sample_interval_seconds must be positive")
        if self.projection_safety_factor < 1:
            raise ValueError("projection_safety_factor must be at least 1")
        if self.sklearn_working_memory_mb < 1:
            raise ValueError("sklearn_working_memory_mb must be positive")
        return self


class PilotConfig(_Model):
    fold: int
    seed: int
    stage_a_sizes: tuple[int, ...]
    worst_case_sizes: tuple[int, ...]
    job_time_limit_minutes: float

    @model_validator(mode="after")
    def _check(self) -> PilotConfig:
        for name in ("stage_a_sizes", "worst_case_sizes"):
            sizes = getattr(self, name)
            if len(sizes) < 2 or min(sizes) < 1 or list(sizes) != sorted(set(sizes)):
                raise ValueError(f"{name} needs at least two increasing positive sizes")
        if self.job_time_limit_minutes <= 0:
            raise ValueError("job_time_limit_minutes must be positive")
        return self


class TrainingConfig(_Model):
    """Validated content of ``configs/training.yaml``."""

    version: Literal[1]
    seed: int
    threads: int
    lean_dtypes: bool
    data: TrainingDataConfig
    metrics: MetricsConfig
    stage_a: StageAConfig
    model_types: dict[str, ModelTypeConfig]
    strategies: StrategiesConfig
    legacy_reference: LegacyReferenceConfig
    tuning: TuningConfig
    latency: LatencyConfig
    stage_b_checkpoint: StageBCheckpointConfig
    stage_c: StageCConfig
    calibration: CalibrationConfig
    leakage_diagnostic: LeakageDiagnosticConfig
    resources: ResourcesConfig
    pilot: PilotConfig

    @model_validator(mode="after")
    def _check(self) -> TrainingConfig:
        if not self.lean_dtypes:
            raise ValueError("lean data types are part of the pre-registered setup for every job")
        if self.threads < 1:
            raise ValueError("threads must be at least 1")
        if set(self.model_types) != set(MODEL_TYPES):
            missing = sorted(set(MODEL_TYPES) - set(self.model_types))
            extra = sorted(set(self.model_types) - set(MODEL_TYPES))
            raise ValueError(
                f"model_types must be the notebook's ten types (missing {missing}, extra {extra})"
            )
        for name, model in self.model_types.items():
            if (model.preprocessing == "native") != (name in NATIVE_TYPES):
                raise ValueError(f"{name}: native preprocessing is for CatBoost/LightGBM/XGBoost")
        expected_finalists = self.stage_a.shortlist_size * 3
        if self.stage_c.finalists != expected_finalists:
            raise ValueError(
                f"Stage C has shortlist_size x 3 strategies = {expected_finalists} finalists"
            )
        return self


# ----------------------------------------------------------------------------- policy.yaml


class Assumption(_Model):
    """One simulated decision-policy input."""

    symbol: str
    description: str
    value: float
    status: str
    source: str

    @field_validator("status")
    @classmethod
    def _simulated(cls, value: str) -> str:
        if value != "simulated":
            raise ValueError("every decision-policy assumption must carry status 'simulated'")
        return value


class PolicyAssumptions(_Model):
    cost_missed_fraud: Assumption
    cost_review: Assumption
    cost_declined_legitimate: Assumption
    review_effectiveness: Assumption
    review_capacity: Assumption

    def values(self) -> dict[str, float]:
        """The headline values, by assumption name."""
        return {name: getattr(self, name).value for name in ASSUMPTION_NAMES}


class Scenario(_Model):
    name: str
    change: dict[str, float]


def _check_assumption_value(name: str, value: float) -> None:
    if name == "review_effectiveness":
        if not 0 < value <= 1:
            raise ValueError(f"{name} must lie in (0, 1], got {value}")
    elif name == "review_capacity":
        if not 0 < value < 1:
            raise ValueError(f"{name} must lie in (0, 1), got {value}")
    elif value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


class PolicyConfig(_Model):
    """Validated content of ``configs/policy.yaml``."""

    label: str
    currency: str
    assumptions: PolicyAssumptions
    scenarios: tuple[Scenario, ...]

    @model_validator(mode="after")
    def _check(self) -> PolicyConfig:
        if "simulated" not in self.label.lower():
            raise ValueError("the policy label must say that its values are simulated")
        headline = self.assumptions.values()
        for name, value in headline.items():
            _check_assumption_value(name, value)
        names = [scenario.name for scenario in self.scenarios]
        if len(set(names)) != len(names) or not all(name.strip() for name in names):
            raise ValueError("scenario names must be unique and non-empty")
        for scenario in self.scenarios:
            if len(scenario.change) != 1:
                raise ValueError(f"scenario {scenario.name!r} must change exactly one assumption")
            ((name, value),) = scenario.change.items()
            if name not in headline:
                raise ValueError(f"scenario {scenario.name!r} changes unknown assumption {name!r}")
            _check_assumption_value(name, value)
            if value == headline[name]:
                raise ValueError(f"scenario {scenario.name!r} repeats the headline value")
        changes = [tuple(scenario.change.items()) for scenario in self.scenarios]
        if len(set(changes)) != len(changes):
            raise ValueError("two scenarios make the same change")
        return self

    def scenario_values(self, name: str) -> dict[str, float]:
        """Headline values with one scenario's change applied."""
        for scenario in self.scenarios:
            if scenario.name == name:
                return self.assumptions.values() | scenario.change
        raise KeyError(name)


# ----------------------------------------------------------------------------------- loading


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Missing configuration file: {path}")
    with path.open(encoding="utf-8") as handle:
        content = yaml.safe_load(handle)
    if not isinstance(content, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")
    return content


def _check_against_project(config: TrainingConfig, project: Project) -> None:
    names = set(project.features.names)
    for column in (*config.data.excluded_columns, *config.data.dropped_features):
        if column not in names:
            raise ConfigError(f"training.yaml names unknown column {column!r}")
    if project.features.time.name not in config.data.excluded_columns:
        raise ConfigError("the time column must be excluded from the features")
    n_folds = len(project.data.development_folds)
    for label, fold in (
        ("stage_a.stability_check.fold", config.stage_a.stability_check.fold),
        ("pilot.fold", config.pilot.fold),
    ):
        if not 1 <= fold <= n_folds:
            raise ConfigError(f"{label} must be between 1 and {n_folds}")
    outside = sorted(set(config.leakage_diagnostic.months) - set(project.data.splits.train_months))
    if outside:
        raise ConfigError(f"the leakage diagnostic may use training months only, not {outside}")
    categorical = {column.name for column in project.features.of_kind("categorical")}
    for label, encoding in (
        ("strategies.s1_original_corrected", config.strategies.s1_original_corrected),
        ("legacy_reference", config.legacy_reference),
    ):
        target_encoded, one_hot = (
            set(encoding.target_encoded_columns),
            set(encoding.one_hot_columns),
        )
        if target_encoded & one_hot or target_encoded | one_hot != categorical:
            raise ConfigError(
                f"{label}: target_encoded_columns and one_hot_columns must split the categorical "
                f"columns {sorted(categorical)} between them"
            )


def parse_training_config(raw: dict[str, Any], project: Project) -> TrainingConfig:
    """Validate a training configuration mapping against the rules and the project."""
    try:
        config = TrainingConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(str(exc)) from exc
    _check_against_project(config, project)
    return config


def parse_policy_config(raw: dict[str, Any]) -> PolicyConfig:
    """Validate a decision-policy configuration mapping."""
    try:
        return PolicyConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(str(exc)) from exc


def load_training_config(project: Project) -> TrainingConfig:
    """Load and validate ``configs/training.yaml``."""
    return parse_training_config(_read_yaml(project.path(TRAINING_CONFIG)), project)


def load_policy_config(project: Project) -> PolicyConfig:
    """Load and validate ``configs/policy.yaml``."""
    return parse_policy_config(_read_yaml(project.path(POLICY_CONFIG)))
