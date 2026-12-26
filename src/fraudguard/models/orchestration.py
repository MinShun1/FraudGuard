"""Training orchestration: Stage A, the stability check, Stage B and Stage C (milestone M4).

Every heavy job goes through a *runner*. In production it is a monitored child process under
the memory policy (``fraudguard.resources.run_job``); tests run jobs in-process on synthetic
data. Each stage fixes its job list when it starts and records every job's outcome in
``artifacts/runs/<stage>.json``. A memory stop marks the job "aborted: memory", leaves every
later job pending and halts the stage: nothing is shrunk, skipped or retried with other
settings. Pre-registered gates also stop and ask: a changed shortlist after the stability
check, a Stage B time estimate above the owner's limit, and an exact tie in Stage C. Stage B
journals every search, so an interrupted run can be continued without repeating or mixing
results (protocol A1.12, ``fraudguard.models.journal``).

Data access: Stage A, the stability check and Stage B use months 0-4 only (development folds);
Stage C refits on months 0-4 and is the only stage that uses month 5. Months 6-7 are never
returned to this code.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraudguard.config import ConfigError, Project, load_project
from fraudguard.data.splits import development_row_ids, load_development_frame
from fraudguard.evaluation.metrics import pr_auc, recall_at_fpr, roc_auc
from fraudguard.evaluation.selection import Finalist, select_champion
from fraudguard.evaluation.ties import as_text, exact_mean_recall, fold_counts, mean_of, rank_key
from fraudguard.features.pipeline import (
    SYNTHETIC_OVERSAMPLING,
    model_inputs,
    pipeline_steps,
    recipe_for,
)
from fraudguard.features.sampling import load_stage_a_sample
from fraudguard.models.artifacts import build_metadata, measure_latency, save_pipeline
from fraudguard.models.families import threads_only
from fraudguard.models.journal import (
    FileLock,
    FingerprintMismatchError,
    JournalError,
    NothingToResumeError,
    ResumeRequiredError,
    environment_fingerprint,
)
from fraudguard.models.strategies import (
    FitResult,
    StrategyChoice,
    fit_pipeline,
    natural_rate_diagnostics,
    refit_rounds,
    with_iterations,
)
from fraudguard.models.tuning import (
    TUNED_STRATEGIES,
    JournalTarget,
    TrialFailedError,
    TrialOutcome,
    inspect_search,
    run_search,
)
from fraudguard.provenance import CodeChangedError, provenance
from fraudguard.reporting import write_report
from fraudguard.resources import GIB, MemoryBudgetError, MemoryPolicy, run_job
from fraudguard.tracking import Tracker
from fraudguard.training_config import MODEL_TYPES, TrainingConfig, load_training_config

RUNS_DIR = Path("artifacts/runs")
#: One journal per Stage B search (protocol A1.12); git-ignored and not a DVC output, so
#: ``dvc repro`` never deletes it.
STAGE_B_JOURNALS = RUNS_DIR / "stage_b"
MODELS_DIR = Path("artifacts/models")
REPORTS = Path("reports/models")
PILOT_JSON = REPORTS / "timing_pilot.json"

#: How the month-5 bootstrap intervals may be read (owner's methodological note before M5).
INTERVALS_NOTE = (
    "The bootstrap intervals are an operational device of the pre-registered selection rule, "
    "not independent statistical inference: the leader is chosen on the same month-5 rows that "
    "the intervals are computed on, and no correction for multiple comparisons is applied."
)

Job = Callable[[dict[str, Any]], dict[str, Any]]
Runner = Callable[[Job, dict[str, Any], str], dict[str, Any]]


class StopAndAskError(RuntimeError):
    """A pre-registered gate stopped the run: the owner decides how to continue."""


class ShortlistChangedError(StopAndAskError):
    """The stability check changed the top two types."""


class StageBCheckpointError(StopAndAskError):
    """The Stage B time estimate exceeds the owner's limit."""


def monitored_runner(policy: MemoryPolicy) -> Runner:
    """Run each job in a child process under the memory budget and watchdog.

    The job's wall time, peak memory and memory budget are added to its payload under
    ``resources`` and recorded in the stage's run log.
    """

    def run(target: Job, spec: dict[str, Any], label: str) -> dict[str, Any]:
        result = run_job(target, label=label, policy=policy, args=(spec,))
        payload = dict(result.payload)
        payload["resources"] = {
            "wall_seconds": round(result.wall_seconds, 1),
            "peak_gib": round(result.peak_bytes / GIB, 3),
            "budget_gib": round(result.budget_bytes / GIB, 2),
            "watchdog_gib": round(result.limit_bytes / GIB, 2),
        }
        return payload

    return run


def in_process_runner(target: Job, spec: dict[str, Any], label: str) -> dict[str, Any]:
    """Run a job in this process (tests on synthetic data)."""
    return target(spec)


class RunLog:
    """A stage's planned jobs and their outcomes, saved after every change.

    With ``keep_previous`` (a resumed Stage B), the earlier log is kept under
    ``previous_attempts`` instead of being replaced.
    """

    def __init__(
        self, project: Project, stage: str, jobs: list[str], *, keep_previous: bool = False
    ) -> None:
        self.path = project.path(RUNS_DIR / f"{stage}.json")
        previous: list[dict[str, Any]] = []
        if keep_previous and self.path.is_file():
            earlier = json.loads(self.path.read_text("utf-8"))
            previous = [*earlier.pop("previous_attempts", []), earlier]
        self.state: dict[str, Any] = {
            "stage": stage,
            "planned": list(jobs),
            "status": dict.fromkeys(jobs, "pending"),
            "details": {},
        }
        if previous:
            self.state["previous_attempts"] = previous
        self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.state, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

    def record(self, job: str, status: str, **details: Any) -> None:
        if job not in self.state["status"]:
            raise KeyError(f"{job!r} is not a planned job")
        self.state["status"][job] = status
        if details:
            self.state["details"][job] = details
        self._save()


def _run(runner: Runner, target: Job, spec: dict[str, Any], job: str, log: RunLog) -> dict:
    try:
        payload = runner(target, spec, job)
    except MemoryBudgetError as exc:
        log.record(job, "aborted: memory", reason=str(exc))
        raise
    except Exception as exc:
        log.record(job, "failed", reason=f"{type(exc).__name__}: {exc}")
        raise
    log.record(job, "ok", **({"resources": payload["resources"]} if "resources" in payload else {}))
    return payload


# ----------------------------------------------------------------------- child-process jobs


@dataclass
class _Data:
    frame: pd.DataFrame
    features: pd.DataFrame
    labels: np.ndarray
    months: np.ndarray
    row_ids: np.ndarray


def _load(
    project: Project, config: TrainingConfig, model_type: str, strategy: str, months: list[int]
) -> _Data:
    frame = load_development_frame(project, months=months)
    missing_codes, _ = recipe_for(model_type, strategy, config)
    features, labels = model_inputs(frame, project, config, missing_codes=missing_codes)
    return _Data(
        frame=frame,
        features=features,
        labels=labels,
        months=frame[project.features.time.name].to_numpy(),
        row_ids=development_row_ids(project, months=months),
    )


def _fit_on(
    data: _Data,
    project: Project,
    config: TrainingConfig,
    spec: dict[str, Any],
    fit_months: list[int],
    eval_months: list[int],
    *,
    early_stopping: bool,
) -> tuple[FitResult, np.ndarray, np.ndarray]:
    fit = np.isin(data.months, fit_months)
    evaluate = np.isin(data.months, eval_months)
    choice = StrategyChoice.from_dict(spec["choice"])
    positions = None
    if choice.strategy == "stage_a":
        if spec.get("full_fit"):
            positions = np.arange(int(fit.sum()))
        else:
            sample = load_stage_a_sample(project, int(spec["stage_a_fold"]))
            positions = np.flatnonzero(np.isin(data.row_ids[fit], sample))
    result = fit_pipeline(
        spec["model_type"],
        choice,
        spec["params"],
        data.features[fit],
        data.labels[fit],
        project,
        config,
        seed=int(spec["seed"]),
        stage_a_positions=positions,
        early_stopping_data=(data.features[evaluate], data.labels[evaluate])
        if early_stopping
        else None,
    )
    return result, fit, evaluate


def _score(
    result: FitResult, data: _Data, evaluate: np.ndarray, config: TrainingConfig
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Raw scores, labels and rank-based metrics of the evaluation rows.

    The metrics use the model's raw scores: S3's prior correction never reaches a ranking, a
    threshold choice or the tie rule (callers pass ``pipeline.corrected(raw)`` to diagnostics).
    """
    with threads_only(config.threads):
        raw = result.pipeline.raw_scores(data.features[evaluate])
    truth = data.labels[evaluate]
    primary = recall_at_fpr(truth, raw, config.metrics.max_fpr)
    flagged = np.asarray(raw, dtype=np.float64) >= primary.threshold
    metrics = {
        "recall_at_fpr": primary.recall,
        "detected_fraud": int((flagged & (truth == 1)).sum()),  # exact recall numerator
        "raw_score_threshold": primary.threshold,
        "achieved_fpr": primary.fpr,
        "roc_auc": roc_auc(truth, raw),
        "pr_auc": pr_auc(truth, raw),
        "eval_rows": len(truth),
        "eval_fraud": int(truth.sum()),
    }
    fold_counts(metrics)  # the counts must reproduce the recall exactly
    return raw, truth, metrics


def fit_and_score(spec: dict[str, Any]) -> dict[str, Any]:
    """Child-process job: fit one pipeline on ``fit_months`` and score ``eval_months``."""
    project = load_project(Path(spec["root"]))
    config = load_training_config(project)
    choice = StrategyChoice.from_dict(spec["choice"])
    months = sorted({*spec["fit_months"], *spec["eval_months"]})
    data = _load(project, config, spec["model_type"], choice.strategy, months)
    result, _, evaluate = _fit_on(
        data, project, config, spec, spec["fit_months"], spec["eval_months"], early_stopping=False
    )
    raw, truth, metrics = _score(result, data, evaluate, config)
    payload: dict[str, Any] = {
        "metrics": metrics,
        "iterations": result.iterations,
        "train_rows": result.rows,
        "train_fraud": result.fraud,
        "beta": result.beta,
        "fraud_weight": result.fraud_weight,
        "preprocessing_steps": pipeline_steps(spec["model_type"], choice.strategy, config),
    }
    if choice.strategy == "s3":
        payload["natural_rate"] = natural_rate_diagnostics(truth, result.pipeline.corrected(raw))
    if spec.get("save_dir"):
        latency = measure_latency(
            result.pipeline, data.frame[evaluate], config.latency, threads=config.threads
        )
        metadata = build_metadata(
            result.pipeline,
            name=spec["name"],
            stage=spec["stage"],
            choice=choice,
            params=spec["params"],
            project=project,
            config=config,
            training={
                "months": list(spec["fit_months"]),
                "rows": result.rows,
                "fraud": result.fraud,
                "beta": result.beta,
                "fraud_weight": result.fraud_weight,
                "iterations": result.iterations,
                "seed": int(spec["seed"]),
            },
            metrics=metrics,
            latency=latency,
        )
        save_pipeline(project.path(spec["save_dir"]), result.pipeline, metadata)
        payload["latency"] = latency
    if spec.get("return_scores"):
        payload["scores"] = raw.tolist()  # ranking scores for the tie rule
        payload["labels"] = truth.astype(int).tolist()
    return payload


def trial_job(spec: dict[str, Any]) -> dict[str, Any]:
    """Child-process job: one Stage B trial, trained and scored on every development fold."""
    project = load_project(Path(spec["root"]))
    config = load_training_config(project)
    choice = StrategyChoice.from_dict(spec["choice"])
    folds = project.data.development_folds
    months = sorted({m for fold in folds for m in (*fold.fit_months, *fold.eval_months)})
    data = _load(project, config, spec["model_type"], choice.strategy, months)
    results = []
    for number, fold in enumerate(folds, start=1):
        result, _, evaluate = _fit_on(
            data,
            project,
            config,
            spec,
            list(fold.fit_months),
            list(fold.eval_months),
            early_stopping=True,
        )
        raw, truth, metrics = _score(result, data, evaluate, config)
        entry: dict[str, Any] = {
            "fold": number,
            "metrics": metrics,
            "iterations": result.iterations,
            "train_rows": result.rows,
            "beta": result.beta,
            "fraud_weight": result.fraud_weight,
        }
        if choice.strategy == "s3":
            entry["natural_rate"] = natural_rate_diagnostics(truth, result.pipeline.corrected(raw))
        results.append(entry)
    return {"folds": results}


# ------------------------------------------------------------------------------- stages


def _log(tracker: Tracker | None, name: str, **fields: Any) -> None:
    if tracker is not None:
        tracker.log_run(name, **fields)


STAGE_A_RULE = (
    "mean recall at 5% FPR over the development folds, compared as exact fractions of the "
    "detected and total fraud counts; on an exact tie, mean PR-AUC; on an exact tie in both, "
    "the configured type order (fraudguard.evaluation.ties)"
)


def rank_types(results: dict[str, dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """Types ranked by the exact-tie rule of ``fraudguard.evaluation.ties``.

    ``results`` maps each type, in the configured type order, to its folds' payloads.
    """
    keyed = []
    for incoming, (model_type, folds) in enumerate(results.items()):
        counts = [fold_counts(fold["metrics"]) for fold in folds.values()]
        precisions = [fold["metrics"]["pr_auc"] for fold in folds.values()]
        row = {
            "model_type": model_type,
            "mean_recall_at_fpr": float(exact_mean_recall(counts)),
            "mean_recall_exact": as_text(exact_mean_recall(counts)),
            "mean_pr_auc": mean_of(precisions),
            "fold_recall_at_fpr": {
                name: fold["metrics"]["recall_at_fpr"] for name, fold in folds.items()
            },
            "fold_detected_fraud": {
                name: list(fold_counts(fold["metrics"])) for name, fold in folds.items()
            },
        }
        keyed.append((rank_key(counts, precisions, incoming), row))
    keyed.sort(key=lambda pair: pair[0])
    ranking = [row for _, row in keyed]
    for (key, row), (next_key, _) in pairwise(keyed):
        row["exact_recall_tie_with_next"] = key[0] == next_key[0]
    if ranking:
        ranking[-1]["exact_recall_tie_with_next"] = False
    return ranking


def run_stage_a(
    project: Project, config: TrainingConfig, *, runner: Runner, tracker: Tracker | None = None
) -> dict[str, Any]:
    """The notebook's ten types on each fold's Stage A sample, scored on full evaluation months."""
    folds = project.data.development_folds
    jobs = [
        (model_type, number) for model_type in MODEL_TYPES for number in range(1, len(folds) + 1)
    ]
    log = RunLog(project, "stage_a", [f"{t}/fold{n}" for t, n in jobs])
    results: dict[str, dict[str, Any]] = {model_type: {} for model_type in MODEL_TYPES}
    for model_type, number in jobs:
        fold = folds[number - 1]
        name = f"{model_type}/fold{number}"
        spec = {
            "root": str(project.root),
            "model_type": model_type,
            "choice": {"strategy": "stage_a"},
            "params": dict(config.model_types[model_type].stage_a_params),
            "fit_months": list(fold.fit_months),
            "eval_months": list(fold.eval_months),
            "stage_a_fold": number,
            "seed": config.seed,
        }
        payload = _run(runner, fit_and_score, spec, name, log)
        results[model_type][f"fold{number}"] = payload
        _log(
            tracker,
            name,
            tags={
                "stage": "stage_a",
                "model_type": model_type,
                "strategy": "stage_a",
                "fold": number,
            },
            params=spec["params"],
            metrics=payload["metrics"],
        )
    ranking = rank_types(results)
    report = {
        "stage": "stage_a",
        "rule": STAGE_A_RULE,
        "ranking": ranking,
        "shortlist": [row["model_type"] for row in ranking[: config.stage_a.shortlist_size]],
        "top_k": [row["model_type"] for row in ranking[: config.stage_a.stability_check.top_k]],
        "results": results,
        "provenance": provenance(project),
    }
    write_report(
        project, report, REPORTS / "stage_a.json", REPORTS / "stage_a.md", render_ranking(report)
    )
    return report


def run_stability_check(
    project: Project,
    config: TrainingConfig,
    stage_a: dict[str, Any],
    *,
    runner: Runner,
    tracker: Tracker | None = None,
) -> dict[str, Any]:
    """The top types refit on one fold's full fit data; a changed top two stops and asks.

    The report also carries the Stage B time estimate of the shortlist (plan, section 1.1),
    so the timing pilot's report must exist before any job starts.
    """
    if not project.path(PILOT_JSON).is_file():
        raise FileNotFoundError(f"{PILOT_JSON.as_posix()} is needed for the Stage B estimate")
    check = config.stage_a.stability_check
    fold = project.data.development_folds[check.fold - 1]
    candidates = list(stage_a["top_k"])
    log = RunLog(project, "stability_check", candidates)
    results = {}
    for model_type in candidates:
        spec = {
            "root": str(project.root),
            "model_type": model_type,
            "choice": {"strategy": "stage_a"},
            "full_fit": True,
            "params": dict(config.model_types[model_type].stage_a_params),
            "fit_months": list(fold.fit_months),
            "eval_months": list(fold.eval_months),
            "seed": config.seed,
        }
        results[model_type] = _run(runner, fit_and_score, spec, model_type, log)
        _log(
            tracker,
            f"stability/{model_type}",
            tags={"stage": "stability_check", "model_type": model_type, "strategy": "stage_a_full"},
            params=spec["params"],
            metrics=results[model_type]["metrics"],
        )
    keyed = sorted(
        (
            rank_key(
                [fold_counts(results[t]["metrics"])], [results[t]["metrics"]["pr_auc"]], incoming
            ),
            t,
        )
        for incoming, t in enumerate(candidates)  # incoming order: the Stage A ranking
    )
    ranking = [model_type for _, model_type in keyed]
    top = ranking[: config.stage_a.shortlist_size]
    changed = set(top) != set(stage_a["shortlist"])
    report = {
        "stage": "stability_check",
        "fold": check.fold,
        "rule": (
            "full-data recall at 5% FPR compared as exact counts; on an exact tie, PR-AUC; on an "
            "exact tie in both, the Stage A ranking; the top two are compared as a set"
        ),
        "stage_a_shortlist": list(stage_a["shortlist"]),
        "full_data_ranking": ranking,
        "full_data_top": top,
        "shortlist_changed": changed,
        "action": "stop and ask the owner" if changed else "continue with the Stage A shortlist",
        "stage_b_estimate": stage_b_estimate(project, config, list(stage_a["shortlist"])),
        "results": results,
        "provenance": provenance(project),
    }
    if changed:
        report["stage_b_estimate_full_data_top"] = stage_b_estimate(project, config, top)
    write_report(
        project,
        report,
        REPORTS / "stability_check.json",
        REPORTS / "stability_check.md",
        render_stability(report),
    )
    if changed:
        raise ShortlistChangedError(
            f"the full-data top two {top} differ from the Stage A shortlist {stage_a['shortlist']}"
        )
    return report


def stage_b_estimate(project: Project, config: TrainingConfig, shortlist: list[str]) -> dict:
    """Stage B time estimate for a shortlist, from the timing pilot's worst-case upper bounds."""
    path = project.path(PILOT_JSON)
    if not path.is_file():
        raise FileNotFoundError(f"{PILOT_JSON.as_posix()} is needed for the Stage B estimate")
    per_type = json.loads(path.read_text("utf-8"))["budget"]["stage_b_per_type_seconds"]
    hours = {model_type: per_type[model_type] / 3600 for model_type in shortlist}
    total = sum(hours.values())
    limit = config.stage_b_checkpoint.max_estimated_hours
    return {
        "shortlist": list(shortlist),
        "per_type_hours": hours,
        "estimate_hours": total,
        "limit_hours": limit,
        "exceeds_limit": total > limit,
        "basis": "timing pilot worst-case upper bounds (reports/models/timing_pilot.json)",
    }


def resolve_shortlist(
    stability: dict[str, Any], owner_choice: list[str] | None, size: int
) -> tuple[list[str], str]:
    """The Stage B shortlist and where it comes from.

    The stability check confirms the Stage A shortlist or, when the full-data top two differ,
    stops and asks (protocol A1.1). In that case only the owner's choice opens Stage B: ``size``
    different types among those the check refit on full data. They run in the order of its
    ranking, so the order typed on a command line never matters. A shortlist the check
    confirmed cannot be replaced.
    """
    confirmed = "confirmed by the stability check"
    if owner_choice is None:
        if stability["shortlist_changed"]:
            raise ShortlistChangedError(
                "the stability check changed the shortlist: the owner decides first (--shortlist)"
            )
        return list(stability["stage_a_shortlist"]), confirmed
    ranking = stability["full_data_ranking"]
    chosen = set(owner_choice)
    if len(owner_choice) != size or len(chosen) != size or not chosen <= set(ranking):
        raise ConfigError(
            f"--shortlist takes {size} different types among {', '.join(ranking)} (the types the "
            f"stability check refit), not {', '.join(owner_choice)}"
        )
    if stability["shortlist_changed"]:
        basis = "the owner's choice after the stability check changed the top two"
    elif chosen == set(stability["stage_a_shortlist"]):
        basis = confirmed
    else:
        raise ConfigError(
            "the stability check confirmed the shortlist "
            f"{', '.join(stability['stage_a_shortlist'])}: --shortlist cannot replace it"
        )
    return [model_type for model_type in ranking if model_type in chosen], basis


def journal_path(project: Project, job: str) -> Path:
    """The journal of one Stage B search, e.g. ``artifacts/runs/stage_b/xgboost__s2.jsonl``."""
    return project.path(STAGE_B_JOURNALS / (job.replace("/", "__") + ".jsonl"))


def run_stage_b(
    project: Project,
    config: TrainingConfig,
    shortlist: list[str],
    *,
    runner: Runner,
    tracker: Tracker | None = None,
    owner_approved: bool = False,
    shortlist_basis: str | None = None,
    search_overrides: dict[str, Any] | None = None,
    resume: bool = False,
    rerun_memory_aborted: bool = False,
    continue_after_failure: bool = False,
    environment: dict[str, Any] | None = None,
    code_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """One search per shortlisted type and strategy, after the owner's time checkpoint.

    ``shortlist_basis`` (from :func:`resolve_shortlist`) is recorded in the reports.

    Every search keeps a journal (protocol A1.12). Stage B holds a lock of its own for the whole
    run. Without ``resume`` it refuses to start while journals of an earlier run exist; with
    it, every existing journal is verified (integrity, fingerprint, sampler replay, budget rule)
    before anything is written or trained, finished searches are rebuilt from their journals
    without training, and the interrupted search continues. Owner approvals for a resume:
    ``rerun_memory_aborted`` runs again, with the same settings, a trial a memory stop ended;
    ``continue_after_failure`` continues past a failed trial with the sampler's next proposal
    (protocol A1.14). ``code_check`` runs before and after every trial (the CLI passes
    ``fraudguard.provenance.CodeGuard`` bound to the run's commit, protocol A1.13).
    ``environment`` replaces the computed setup fingerprint (tests only).
    """
    if (rerun_memory_aborted or continue_after_failure) and not resume:
        raise ValueError("an approval to continue a stopped search is only possible in a resume")
    folds = len(project.data.development_folds)
    jobs = [f"{model_type}/{strategy}" for model_type in shortlist for strategy in TUNED_STRATEGIES]
    overrides = search_overrides or {}
    directory = project.path(STAGE_B_JOURNALS)
    with FileLock(directory / "stage_b.lock", "Stage B"):
        paths = {job: journal_path(project, job) for job in jobs}
        existing = [job for job in jobs if paths[job].exists()]
        planned = set(paths.values())
        others = sorted(path.name for path in directory.glob("*.jsonl") if path not in planned)
        where = STAGE_B_JOURNALS.as_posix()
        if not resume and (existing or others):
            raise ResumeRequiredError(
                f"journals of an earlier Stage B run exist in {where}: continue them with "
                "--resume (protocol A1.12), or move them away to start over; nothing is deleted "
                "or overwritten"
            )
        if resume and others:
            raise FingerprintMismatchError(
                f"{where} holds journals of searches outside this shortlist ({', '.join(others)}):"
                " the interrupted run had another shortlist; nothing is reused"
            )
        if resume and not existing:
            raise NothingToResumeError(f"a resume was requested, but {where} holds no journal")
        setup = (
            environment
            if environment is not None
            else environment_fingerprint(project, shortlist=shortlist)
        )
        targets = {
            job: JournalTarget(
                paths[job], setup, resume, rerun_memory_aborted, continue_after_failure
            )
            for job in jobs
        }
        verified: dict[str, Any] = {}
        for job in existing:  # every journal is checked before anything is written or trained
            model_type, strategy = job.split("/")
            verified[job] = inspect_search(
                model_type, strategy, config, folds=folds, journal=targets[job], **overrides
            )
        if rerun_memory_aborted and not any(v["memory_stop_pending"] for v in verified.values()):
            raise JournalError(
                "a re-run of a memory-stopped trial was approved, but no search ended with a "
                "memory stop"
            )
        if continue_after_failure and not any(v["failed_trial_pending"] for v in verified.values()):
            raise JournalError(
                "continuing after a failed trial was approved, but no search stopped at a "
                "failed trial"
            )
        return _stage_b_searches(
            project, config, shortlist, jobs, targets, verified, folds, overrides,
            runner=runner, tracker=tracker, owner_approved=owner_approved,
            shortlist_basis=shortlist_basis, resume=resume, code_check=code_check,
        )  # fmt: skip


def _stage_b_searches(
    project: Project,
    config: TrainingConfig,
    shortlist: list[str],
    jobs: list[str],
    targets: dict[str, JournalTarget],
    verified: dict[str, Any],
    folds: int,
    overrides: dict[str, Any],
    *,
    runner: Runner,
    tracker: Tracker | None,
    owner_approved: bool,
    shortlist_basis: str | None,
    resume: bool,
    code_check: Callable[[], None] | None,
) -> dict[str, Any]:
    estimate = stage_b_estimate(project, config, shortlist) | {
        "owner_approved": owner_approved,
        "shortlist_basis": shortlist_basis,
    }
    write_report(
        project,
        estimate,
        REPORTS / "stage_b_checkpoint.json",
        REPORTS / "stage_b_checkpoint.md",
        render_checkpoint(estimate),
    )
    if estimate["exceeds_limit"] and not owner_approved:
        raise StageBCheckpointError(
            f"estimated {estimate['estimate_hours']:.1f} h exceeds the {estimate['limit_hours']:g} h "
            "limit: stop and wait for the owner's approval"
        )
    log = RunLog(project, "stage_b", jobs, keep_previous=resume)
    searches: dict[str, Any] = {}
    for model_type in shortlist:
        for strategy in TUNED_STRATEGIES:
            job = f"{model_type}/{strategy}"

            def evaluate(
                params: dict[str, Any],
                choice: StrategyChoice,
                model_type: str = model_type,
                job: str = job,
            ) -> TrialOutcome:
                spec = {
                    "root": str(project.root),
                    "model_type": model_type,
                    "choice": choice.as_dict(),
                    "params": params,
                    "seed": config.seed,
                }
                payload = runner(trial_job, spec, f"{job}/trial")
                scored = payload["folds"]
                details: dict[str, Any] = {"folds": scored}
                if "resources" in payload:
                    details["resources"] = payload["resources"]
                return TrialOutcome(
                    fold_scores=[f["metrics"]["recall_at_fpr"] for f in scored],
                    iterations=[f["iterations"] for f in scored],
                    details=details,
                    fold_counts=[fold_counts(f["metrics"]) for f in scored],
                    fold_pr_auc=[f["metrics"]["pr_auc"] for f in scored],
                )

            def on_trial(
                record: dict[str, Any],
                model_type: str = model_type,
                strategy: str = strategy,
                job: str = job,
            ) -> None:
                _log(
                    tracker,
                    f"{job}/trial{record['number']}",
                    tags={"stage": "stage_b", "model_type": model_type, "strategy": strategy},
                    params=record["params"] | {"choice": record["choice"]},
                    metrics={"mean_recall_at_fpr": record["score"]}
                    | {
                        f"fold{i}_recall_at_fpr": v
                        for i, v in enumerate(record["fold_scores"], start=1)
                    },
                )

            try:
                result = run_search(
                    model_type,
                    strategy,
                    config,
                    evaluate,
                    folds=folds,
                    on_trial=on_trial,
                    journal=targets[job],
                    code_check=code_check,
                    **overrides,
                )
            except MemoryBudgetError as exc:
                log.record(job, "aborted: memory", reason=str(exc))
                raise
            except CodeChangedError as exc:
                log.record(job, "stopped: code changed", reason=str(exc))
                raise
            except TrialFailedError as exc:
                log.record(job, "stopped: trial failed", reason=str(exc))
                raise
            except Exception as exc:
                log.record(job, "failed", reason=f"{type(exc).__name__}: {exc}")
                raise
            log.record(
                job,
                "ok",
                trials=result.completed,
                limit_extended=result.limit_extended,
                resumes=len(result.resumes),
            )
            searches[job] = asdict(result)
    finalists = [
        {
            "name": job,
            "model_type": search["model_type"],
            "strategy": search["strategy"],
            "params": search["best_params"],
            "choice": search["best_choice"],
            "fold_scores": search["best_fold_scores"],
            "iterations": search["best_iterations"],
            "trial": search["best_number"],
        }
        for job, search in searches.items()
    ]
    report = {
        "stage": "stage_b",
        "checkpoint": estimate,
        "searches": searches,
        "finalists": finalists,
        "journals": {
            "directory": STAGE_B_JOURNALS.as_posix(),
            "resumed": resume,
            "verified_before_start": verified,
        },
        "provenance": provenance(project),
    }
    write_report(
        project, report, REPORTS / "tuning.json", REPORTS / "tuning.md", render_tuning(report)
    )
    return report


def run_stage_c(
    project: Project,
    config: TrainingConfig,
    tuning: dict[str, Any],
    *,
    runner: Runner,
    tracker: Tracker | None = None,
) -> dict[str, Any]:
    """Refit the finalists on months 0-4, score month 5, apply the tie rule."""
    finalists = tuning["finalists"]
    log = RunLog(project, "stage_c", [finalist["name"] for finalist in finalists])
    payloads = {}
    rounds: dict[str, int | None] = {}
    for finalist in finalists:
        params = dict(finalist["params"])
        counts = list(finalist["iterations"])
        rounds[finalist["name"]] = None
        if finalist["model_type"] in config.tuning.early_stopping.applies_to:
            # The folds' best iteration counts, averaged, halves rounded up (refit_rounds).
            rounds[finalist["name"]] = refit_rounds(counts)
            params = with_iterations(finalist["model_type"], params, refit_rounds(counts))
        elif any(count is not None for count in counts):
            raise ValueError(
                f"{finalist['name']}: iteration counts recorded without early stopping"
            )
        spec = {
            "root": str(project.root),
            "model_type": finalist["model_type"],
            "choice": finalist["choice"],
            "params": params,
            "fit_months": list(project.data.splits.train_months),
            "eval_months": list(project.data.splits.validation_months),
            "seed": config.seed,
            "save_dir": (MODELS_DIR / finalist["name"].replace("/", "_")).as_posix(),
            "name": finalist["name"],
            "stage": "stage_c",
            "return_scores": True,
        }
        payloads[finalist["name"]] = _run(runner, fit_and_score, spec, finalist["name"], log)
        _log(
            tracker,
            f"stage_c/{finalist['name']}",
            tags={
                "stage": "stage_c",
                "model_type": finalist["model_type"],
                "strategy": finalist["strategy"],
            },
            params=params,
            metrics=payloads[finalist["name"]]["metrics"]
            | {
                "latency_ms_per_1000_rows": payloads[finalist["name"]]["latency"][
                    "ms_per_1000_rows"
                ]
            },
        )
    names = list(payloads)
    strategy_of = {finalist["name"]: finalist["strategy"] for finalist in finalists}
    labels = np.asarray(payloads[names[0]]["labels"])
    if any(payloads[name]["labels"] != payloads[names[0]]["labels"] for name in names[1:]):
        raise RuntimeError("finalists were not scored on the same rows")
    selection = select_champion(
        labels,
        [
            Finalist(
                name=name,
                scores=np.asarray(payloads[name]["scores"]),
                preprocessing_steps=payloads[name]["preprocessing_steps"],
                synthetic_oversampling=strategy_of[name] in SYNTHETIC_OVERSAMPLING,
                latency_ms_per_1000_rows=payloads[name]["latency"]["ms_per_1000_rows"],
            )
            for name in names
        ],
        max_fpr=config.metrics.max_fpr,
        resamples=config.metrics.bootstrap.resamples,
        seed=config.metrics.bootstrap.seed,
        confidence=config.metrics.bootstrap.confidence,
    )
    report = {
        "stage": "stage_c",
        "champion": selection.champion,
        "leader": selection.leader,
        "steps": selection.steps,
        "recall_at_fpr": selection.recall_at_fpr,
        "recall_differences": {k: asdict(v) for k, v in selection.recall_differences.items()},
        "pr_auc": selection.pr_auc,
        "pr_auc_differences": {k: asdict(v) for k, v in selection.pr_auc_differences.items()},
        "finalists": {
            name: {key: value for key, value in payload.items() if key not in ("scores", "labels")}
            | {"refit_rounds": rounds[name]}
            for name, payload in payloads.items()
        },
        "label": "month-5 development estimates; month 5 also selects the champion",
        "intervals_note": INTERVALS_NOTE,
        "provenance": provenance(project),
    }
    write_report(
        project,
        report,
        REPORTS / "selection.json",
        REPORTS / "selection.md",
        render_selection(report),
    )
    return report


# ------------------------------------------------------------------------------ reports


def render_ranking(report: dict[str, Any]) -> str:
    lines = [
        "# Stage A: benchmark of the notebook's ten model types",
        "",
        f"Rule: {report['rule']}.",
        "",
        f"Shortlist: {', '.join(report['shortlist'])}; stability check: "
        f"{', '.join(report['top_k'])}.",
        "",
        "| Rank | Type | Recall fold 1 | Recall fold 2 | Mean recall at 5% FPR (exact) | Mean PR-AUC |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(report["ranking"], start=1):
        folds = list(row["fold_recall_at_fpr"].values())
        lines.append(
            f"| {rank} | `{row['model_type']}` | {folds[0]:.4f} | {folds[1]:.4f} | "
            f"{row['mean_recall_at_fpr']:.4f} ({row['mean_recall_exact']}) | {row['mean_pr_auc']:.4f} |"
        )
    ties = [
        f"{row['model_type']} and {after['model_type']}"
        for row, after in pairwise(report["ranking"])
        if row["exact_recall_tie_with_next"]
    ]
    lines += [
        "",
        "Exact ties in mean recall: "
        + (
            "; ".join(ties) + " (resolved by mean PR-AUC, then the configured type order)."
            if ties
            else "none."
        ),
        "",
        "Stage A is a screen: each type trains on its fold's sample (all fraud and 25% of the "
        "legitimate applications) with the notebook's settings, which can lower a type's "
        "performance and change the ranking; evaluation months are scored in full.",
    ]
    return "\n".join(lines) + "\n"


def render_stability(report: dict[str, Any]) -> str:
    lines = [
        "# Shortlist stability check",
        "",
        f"Rule: {report['rule']}.",
        "",
        f"| Type | Full fold-{report['fold']} recall at 5% FPR | Detected / fraud | PR-AUC |",
        "|---|---:|---:|---:|",
    ]
    for model_type in report["full_data_ranking"]:
        metrics = report["results"][model_type]["metrics"]
        lines.append(
            f"| `{model_type}` | {metrics['recall_at_fpr']:.4f} | "
            f"{metrics['detected_fraud']:,} / {metrics['eval_fraud']:,} | {metrics['pr_auc']:.4f} |"
        )
    estimate = report["stage_b_estimate"]
    per_type = ", ".join(
        f"{name} {hours:.2f} h" for name, hours in estimate["per_type_hours"].items()
    )
    lines += [
        "",
        f"Stage A shortlist: {', '.join(report['stage_a_shortlist'])}. Full-data top two: "
        f"{', '.join(report['full_data_top'])}. Action: {report['action']}.",
        "",
        f"Stage B estimate for the Stage A shortlist: {estimate['estimate_hours']:.2f} h "
        f"({per_type}); limit {estimate['limit_hours']:g} h; "
        + (
            "**exceeds the limit: stop and ask**."
            if estimate["exceeds_limit"]
            else "within the limit."
        )
        + f" Basis: {estimate['basis']}.",
    ]
    return "\n".join(lines) + "\n"


def render_checkpoint(estimate: dict[str, Any]) -> str:
    verdict = (
        "exceeds the limit: stop and wait for the owner's approval"
        if estimate["exceeds_limit"] and not estimate["owner_approved"]
        else "within the limit or approved by the owner"
    )
    basis = f" ({estimate['shortlist_basis']})" if estimate.get("shortlist_basis") else ""
    return (
        "# Stage B time checkpoint\n\n"
        f"Shortlist: {', '.join(estimate['shortlist'])}{basis}. Estimated Stage B time: "
        f"{estimate['estimate_hours']:.1f} h (limit {estimate['limit_hours']:g} h; "
        f"{estimate['basis']}). Verdict: {verdict}.\n"
    )


def render_tuning(report: dict[str, Any]) -> str:
    lines = [
        "# Stage B: tuning",
        "",
        "| Search | Trials | Limit extended | Best mean recall at 5% FPR | Best choice |",
        "|---|---:|---|---:|---|",
    ]
    for job, search in report["searches"].items():
        lines.append(
            f"| `{job}` | {search['completed']} | {'yes' if search['limit_extended'] else 'no'} | "
            f"{search['best_score']:.4f} | {search['best_choice']} |"
        )
    resumed = {job: len(s["resumes"]) for job, s in report["searches"].items() if s.get("resumes")}
    if resumed:
        listed = ", ".join(f"`{job}` ({count}x)" for job, count in resumed.items())
        lines += [
            "",
            f"Continued from their journals after an interruption (protocol A1.12): {listed}.",
        ]
    reruns = [
        f"`{job}` trial {trial['number']}"
        for job, search in report["searches"].items()
        for trial in search["trials"]
        if trial.get("rerun_of_memory_stop")
    ]
    if reruns:
        lines += [
            "",
            f"Re-run after a memory stop, with the owner's approval: {', '.join(reruns)}.",
        ]
    failed = [
        f"`{job}` trial {resume['continue_after_failure']}"
        for job, search in report["searches"].items()
        for resume in search.get("resumes", [])
        if resume.get("continue_after_failure") is not None
    ]
    if failed:
        lines += [
            "",
            "Failed, recorded, not counted; continued with the owner's approval (protocol "
            f"A1.14): {', '.join(failed)}.",
        ]
    return "\n".join(lines) + "\n"


def render_selection(report: dict[str, Any]) -> str:
    lines = [
        "# Stage C: champion selection on month 5",
        "",
        f"Champion: `{report['champion']}`. These are {report['label']}.",
        "",
        "| Finalist | Recall at 5% FPR | Pipeline steps | Latency (ms per 1,000 rows) |",
        "|---|---:|---:|---:|",
    ]
    for name, payload in report["finalists"].items():
        lines.append(
            f"| `{name}` | {report['recall_at_fpr'][name]:.4f} | {payload['preprocessing_steps']} | "
            f"{payload['latency']['ms_per_1000_rows']:.1f} |"
        )
    lines += ["", "Steps of the tie rule:", "", *[f"- {step}" for step in report["steps"]], ""]
    lines += [
        "Paired bootstrap intervals of each difference from the leader (finalist minus leader):",
        "",
        "| Finalist | Recall difference interval | PR-AUC difference interval |",
        "|---|---|---|",
    ]
    for name in report["finalists"]:
        cells = []
        for key in ("recall_differences", "pr_auc_differences"):
            interval = report[key].get(name)
            cells.append(f"[{interval['low']:+.4f}, {interval['high']:+.4f}]" if interval else "-")
        lines.append(f"| `{name}` | {cells[0]} | {cells[1]} |")
    lines += ["", f"**Reading the intervals.** {report['intervals_note']}", ""]
    return "\n".join(lines)
