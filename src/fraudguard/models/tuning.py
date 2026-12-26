"""Hyperparameter search for Stage B (Phase 2 plan, section 1.3; protocol A1.1, A1.12-A1.14).

Optuna's TPE sampler, with a fixed seed, proposes the type's search-space parameters and the
strategy's own setting (S1: fraud class weight; S2: class weighting; S3: undersampling ratio).
Every trial is trained and scored on both development folds before it counts: there is no
pruner, an interrupted or failed trial is discarded and never scored on one fold, and a trial
reporting fewer fold scores than there are folds is refused. The score is the mean recall at
5% FPR over the folds; each fold's value and best boosting round are kept. The best trial
follows the exact-tie rule (``fraudguard.evaluation.ties``): the highest mean recall compared
as exact fractions, then the highest mean PR-AUC, then the earlier trial.

Budget: no new trial starts after the configured number of completed trials or once the time
limit has passed; a running trial always finishes; if fewer than the minimum number of trials
have completed when the time limit passes, trials continue until the minimum is reached and
the extension is reported. One trial at a time. A memory stop ends the search at once (stop and
ask); it is never retried with other settings.

Failed trials (protocol A1.14, the owner's decision of 2026-12-22): a trial that fails for any
reason other than memory is recorded with its error, discarded and not counted as completed,
and the search stops at once (stop and ask). It continues only with the owner's explicit
approval, recorded in the journal; it then goes on with the sampler's next proposal. The failed
trial is never repeated and no parameter changes; its time counts toward the time limit.

Journal and resume (protocol A1.12, ``fraudguard.models.journal``). With a journal, every
finished trial is written to disk the moment it finishes, and a later run may continue the
search when the journal's fingerprint matches. The search is then replayed: the seeded sampler
is asked for every journaled trial again, must propose exactly the recorded parameters and reach
exactly the recorded random-number state (:func:`sampler_state`), and is told the recorded
outcome; every journaled trial must also have been allowed to start by the budget rule above.
The rules themselves do not change. The search time carries over: a continued search counts on
from the elapsed time recorded when its last finished trial ended, so neither an unfinished
attempt nor the interruption is counted, and the stopping decisions are those of a search that
was never interrupted. An unfinished trial is never reused: its trial number gets the same
proposal again and runs from scratch. A memory stop is followed by a re-run of the same trial,
with the same settings, only on the owner's explicit approval.

Code check (protocol A1.13): Stage B checks immediately before every trial starts and
immediately after it ends that the code and configuration are still the commit the run started
from. If not, the search stops; the trial that ran during the change is not recorded, so a
search never holds trials from two versions of the code.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from fraudguard.evaluation.ties import as_text, exact_mean_recall, mean_of
from fraudguard.models.families import accepts_sample_weight
from fraudguard.models.journal import (
    FailedTrialPendingError,
    FileLock,
    JournalCorruptError,
    MemoryAbortPendingError,
    ReplayMismatchError,
    SearchJournal,
    canonical_json,
    check_header,
    lock_path,
    plain,
    read_journal,
)
from fraudguard.models.strategies import StrategyChoice
from fraudguard.resources import MemoryBudgetError
from fraudguard.training_config import TrainingConfig

TUNED_STRATEGIES: tuple[str, ...] = ("s1", "s2", "s3")


class SearchFailedError(RuntimeError):
    """The search ended without a single completed trial."""


class TrialFailedError(RuntimeError):
    """A trial failed (an error other than memory): it is recorded and not counted, and the
    search stops until the owner approves continuing (protocol A1.14)."""


@dataclass(frozen=True)
class TrialOutcome:
    fold_scores: list[float]
    iterations: list[int | None]
    details: dict[str, Any] = field(default_factory=dict)
    #: (detected, fraud cases) per fold and PR-AUC per fold, for the exact-tie rule. Stage B
    #: always supplies them; without them (unit tests) the float mean decides alone.
    fold_counts: list[tuple[int, int]] | None = None
    fold_pr_auc: list[float] | None = None

    @property
    def score(self) -> float:
        """The objective Optuna sees: the mean recall at 5% FPR over the folds."""
        return float(np.mean(self.fold_scores))


def _best_key(record: dict[str, Any]) -> tuple[Fraction, float, int]:
    """Larger is better: exact mean recall, then mean PR-AUC, then the earlier trial."""
    if record.get("fold_counts"):
        recall = exact_mean_recall([tuple(pair) for pair in record["fold_counts"]])
    else:
        recall = Fraction(record["score"])
    pr = mean_of(record["fold_pr_auc"]) if record.get("fold_pr_auc") else float("-inf")
    return (recall, pr, -record["number"])


Evaluate = Callable[[dict[str, Any], StrategyChoice], TrialOutcome]


def suggest(
    trial: Any, model_type: str, strategy: str, config: TrainingConfig
) -> tuple[dict[str, Any], StrategyChoice]:
    """The trial's model parameters and strategy choice."""
    settings = config.model_types[model_type]
    params: dict[str, Any] = dict(settings.tuning_fixed)
    for name, spec in settings.search_space.items():
        if spec.type == "int":
            params[name] = trial.suggest_int(name, int(spec.low), int(spec.high), log=spec.log)
        elif spec.type == "float":
            params[name] = trial.suggest_float(name, spec.low, spec.high, log=spec.log)
        else:
            params[name] = trial.suggest_categorical(name, list(spec.choices or ()))
    weighted = accepts_sample_weight(model_type)
    strategies = config.strategies
    if strategy == "s1":
        s1 = strategies.s1_original_corrected
        weight = (
            trial.suggest_categorical("fraud_weight", list(s1.fraud_class_weights))
            if weighted
            else None
        )
        return params, StrategyChoice(
            "s1", fraud_weight=weight, legitimate_per_fraud=s1.legitimate_per_fraud
        )
    if strategy == "s2":
        options = list(strategies.s2_full_data.class_weighting_options)
        weighting = trial.suggest_categorical("class_weighting", options) if weighted else "none"
        return params, StrategyChoice("s2", class_weighting=weighting)
    if strategy == "s3":
        options = list(strategies.s3_undersampled_corrected.legitimate_per_fraud_options)
        ratio = trial.suggest_categorical("legitimate_per_fraud", options)
        return params, StrategyChoice("s3", legitimate_per_fraud=ratio)
    raise ValueError(f"Stage B tunes {TUNED_STRATEGIES}, not {strategy!r}")


@dataclass
class SearchResult:
    model_type: str
    strategy: str
    best_params: dict[str, Any]
    best_choice: dict[str, Any]
    best_score: float
    best_fold_scores: list[float]
    best_iterations: list[int | None]
    best_number: int
    completed: int
    limit_extended: bool
    elapsed_seconds: float
    trials: list[dict[str, Any]]
    #: The journal's resume records (protocol A1.12); empty for a search never interrupted.
    resumes: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class Budget:
    """The approved budget of one search (protocol A1.1); tests may pass smaller values."""

    max_trials: int
    min_trials: int
    time_limit_seconds: float

    @classmethod
    def of(
        cls,
        config: TrainingConfig,
        *,
        max_trials: int | None = None,
        min_trials: int | None = None,
        time_limit_seconds: float | None = None,
    ) -> Budget:
        tuning = config.tuning
        limit = tuning.time_limit_minutes * 60 if time_limit_seconds is None else time_limit_seconds
        return cls(
            max_trials=tuning.max_trials if max_trials is None else max_trials,
            min_trials=tuning.min_trials if min_trials is None else min_trials,
            time_limit_seconds=float(limit),
        )


@dataclass(frozen=True)
class JournalTarget:
    """Where a search keeps its journal, and what a continued search must match (A1.12).

    ``environment`` is the setup outside the search's own settings
    (``fraudguard.models.journal.environment_fingerprint``). ``resume`` allows continuing an
    existing journal. Two owner approvals, each recorded in the journal when used:
    ``rerun_memory_aborted`` runs again, with the same settings, a trial that a memory stop
    ended; ``continue_after_failure`` continues a search past its failed trial with the
    sampler's next proposal (A1.14).
    """

    path: Path
    environment: dict[str, Any]
    resume: bool = False
    rerun_memory_aborted: bool = False
    continue_after_failure: bool = False


def search_fingerprint(
    model_type: str, strategy: str, config: TrainingConfig, budget: Budget, folds: int
) -> dict[str, Any]:
    """The search's own settings: anything here that changes makes its journal unusable."""
    strategy_settings = {
        "s1": config.strategies.s1_original_corrected,
        "s2": config.strategies.s2_full_data,
        "s3": config.strategies.s3_undersampled_corrected,
    }[strategy]
    return plain(
        {
            "search": f"{model_type}/{strategy}",
            "type_settings": config.model_types[model_type].model_dump(mode="json"),
            "strategy_settings": strategy_settings.model_dump(mode="json"),
            "takes_sample_weight": accepts_sample_weight(model_type),
            "tuning": config.tuning.model_dump(mode="json"),
            "budget": asdict(budget),
            "sampler": {"name": "TPESampler", "seed": config.tuning.seed, "pruner": "NopPruner"},
            "folds": folds,
            "metrics": config.metrics.model_dump(mode="json"),
            "training_seed": config.seed,
            "threads": config.threads,
            "lean_dtypes": config.lean_dtypes,
            "data": config.data.model_dump(mode="json"),
        }
    )


def sampler_state(sampler: Any) -> str:
    """SHA-256 of the TPE sampler's random-number generator states.

    Optuna 5.1's TPESampler draws its first trials from a seeded RandomSampler and later ones
    from a generator of its own; both are hashed. They are private attributes, pinned by
    ``uv.lock``; another Optuna version also changes the journal fingerprint.
    """
    try:
        generators = (sampler._rng.rng, sampler._random_sampler._rng.rng)
    except AttributeError as exc:
        raise RuntimeError(
            "cannot read the sampler's random-number state (Optuna's internals changed): "
            "a search cannot be journaled or resumed"
        ) from exc
    digest = hashlib.sha256()
    for generator in generators:
        name, keys, position, has_gauss, cached = generator.get_state(legacy=True)
        digest.update(f"{name}|{position}|{has_gauss}|{float(cached)!r}|".encode())
        digest.update(np.ascontiguousarray(keys, dtype=np.uint32).tobytes())
    return digest.hexdigest()


def _new_study(config: TrainingConfig) -> Any:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=config.tuning.seed),
        pruner=optuna.pruners.NopPruner(),
    )


# ------------------------------------------------------------------------------- replay


@dataclass
class _Progress:
    """The search state rebuilt from a journal (empty for a new search)."""

    records: list[dict[str, Any]] = field(default_factory=list)
    extended: bool = False
    elapsed: float = 0.0  # search time when the last finished trial ended
    next_number: int = 0
    pending_abort: dict[str, Any] | None = None  # a memory stop not approved for a re-run
    rerun: dict[str, Any] | None = None  # an approved memory stop: its trial runs next
    pending_failure: dict[str, Any] | None = None  # a failed trial not approved to continue past
    resumes: list[dict[str, Any]] = field(default_factory=list)
    end: dict[str, Any] | None = None

    @property
    def completed(self) -> int:
        return sum(record["state"] == "complete" for record in self.records)

    @property
    def finished_trials(self) -> int:
        return sum(record["state"] in ("complete", "failed") for record in self.records)


def _same(left: Any, right: Any) -> bool:
    return canonical_json(left) == canonical_json(right)


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _check_budget_rule(
    record: dict[str, Any], progress: _Progress, budget: Budget, where: str
) -> None:
    """The journaled trial is the next one, its times follow the clock, and the approved
    budget rule allowed it to start."""
    number = record.get("number")
    if number != progress.next_number:
        raise JournalCorruptError(
            f"{where}: trial {number!r} where trial {progress.next_number} was due"
        )
    start, end = record.get("elapsed_at_start"), record.get("elapsed_at_end")
    if not (_is_number(start) and _is_number(end) and progress.elapsed <= start <= end):
        raise JournalCorruptError(f"{where}: the trial's times do not follow the search's clock")
    after_limit = start >= budget.time_limit_seconds
    if record.get("started_after_time_limit") is not after_limit:
        raise JournalCorruptError(f"{where}: the time-limit flag does not match the recorded time")
    completed = progress.completed
    if completed >= budget.max_trials or (after_limit and completed >= budget.min_trials):
        raise ReplayMismatchError(
            f"{where}: trial {number} started although the approved budget had ended the search"
        )


def _verify_proposal(proposed: dict[str, Any], record: dict[str, Any], where: str) -> None:
    """The sampler, replayed, made exactly the recorded proposal from the recorded state."""
    if proposed["number"] != record.get("number"):
        raise ReplayMismatchError(
            f"{where}: the sampler is at trial {proposed['number']}, the journal at "
            f"{record.get('number')!r}"
        )
    if not _same(proposed["params"], record.get("params")) or not _same(
        proposed["choice"], record.get("choice")
    ):
        raise ReplayMismatchError(
            f"{where}: the seeded sampler proposed {proposed['params']} {proposed['choice']}, "
            f"not the recorded {record.get('params')} {record.get('choice')}"
        )
    if proposed["sampler_state"] != record.get("sampler_state"):
        raise ReplayMismatchError(
            f"{where}: the sampler's random-number state differs from the recorded one"
        )


def _replay(
    study: Any,
    entries: list[dict[str, Any]],
    model_type: str,
    strategy: str,
    config: TrainingConfig,
    budget: Budget,
    folds: int,
    name: str,
) -> _Progress:
    """Tell the study every journaled trial after verifying it (see the module docstring)."""
    from optuna.trial import TrialState

    progress = _Progress()
    for entry in entries[1:]:
        where = f"{name}, line {entry['seq'] + 1}"
        if progress.end is not None:
            raise JournalCorruptError(f"{where}: a record after the end of the search")
        kind = entry["kind"]
        if kind == "resume":
            approved = entry.get("rerun_memory_aborted")
            if progress.pending_abort is not None:
                if approved != progress.pending_abort["number"]:
                    raise JournalCorruptError(
                        f"{where}: the search continued after a memory stop without the "
                        "owner's approval"
                    )
                progress.rerun, progress.pending_abort = progress.pending_abort, None
            elif approved is not None:
                raise JournalCorruptError(
                    f"{where}: approval for a memory stop that is not pending"
                )
            continued = entry.get("continue_after_failure")
            if progress.pending_failure is not None:
                if continued != progress.pending_failure["number"]:
                    raise JournalCorruptError(
                        f"{where}: the search continued after a failed trial without the "
                        "owner's approval"
                    )
                progress.pending_failure = None
            elif continued is not None:
                raise JournalCorruptError(
                    f"{where}: approval for a failed trial that is not pending"
                )
            progress.resumes.append(entry)
            continue
        if kind == "end":
            if progress.pending_failure is not None or progress.pending_abort is not None:
                raise JournalCorruptError(f"{where}: the search ended at a stop")
            progress.end = entry
            continue
        record = entry.get("record")
        if not isinstance(record, dict):
            raise JournalCorruptError(f"{where}: a {kind} line without its trial record")
        if progress.pending_abort is not None:
            raise JournalCorruptError(f"{where}: a trial after a memory stop that was not approved")
        if progress.pending_failure is not None:
            raise JournalCorruptError(
                f"{where}: a trial after a failed trial that was not approved"
            )
        _check_budget_rule(record, progress, budget, where)
        if kind == "memory_abort":
            if record.get("state") != "aborted: memory" or progress.rerun is not None:
                raise JournalCorruptError(f"{where}: an inconsistent memory stop")
            progress.pending_abort = record  # not told: an approved re-run takes its number
            progress.records.append(record)
            continue
        trial = study.ask()
        params, choice = suggest(trial, model_type, strategy, config)
        proposed = {
            "number": trial.number,
            "params": plain(params),
            "choice": plain(choice.as_dict()),
            "sampler_state": sampler_state(study.sampler),
        }
        _verify_proposal(proposed, record, where)
        if bool(record.get("rerun_of_memory_stop")) != (progress.rerun is not None):
            raise JournalCorruptError(
                f"{where}: the re-run of a memory stop is not where it was approved"
            )
        if progress.rerun is not None:
            _verify_proposal(proposed, progress.rerun, where)
            progress.rerun = None
        state = record.get("state")
        if state == "complete":
            scores = record.get("fold_scores")
            if not (
                isinstance(scores, list)
                and len(scores) == folds
                and _is_number(record.get("score"))
            ):
                raise JournalCorruptError(
                    f"{where}: a complete trial needs a score from {folds} folds"
                )
            study.tell(trial, record["score"])
        elif state == "failed":
            # Told as failed, as in the original run, so the sampler moves on to its next
            # proposal; the search stopped here until the owner approves continuing (A1.14).
            study.tell(trial, state=TrialState.FAIL)
            progress.pending_failure = record
        else:
            raise JournalCorruptError(f"{where}: unknown trial state {state!r}")
        progress.records.append(record)
        progress.elapsed = record["elapsed_at_end"]
        progress.extended = progress.extended or record["started_after_time_limit"]
        progress.next_number += 1
    return progress


def _check_terminal(progress: _Progress, budget: Budget, name: str) -> None:
    """Check that a recorded end follows the approved budget."""
    end = progress.end
    if end is None:
        return
    completed, elapsed = progress.completed, end.get("elapsed_seconds")
    by_trials = end.get("reason") == "max_trials" and completed >= budget.max_trials
    by_time = (
        end.get("reason") == "time_limit"
        and _is_number(elapsed)
        and elapsed >= budget.time_limit_seconds
        and budget.min_trials <= completed < budget.max_trials
    )
    if not (by_trials or by_time) or end.get("completed") != completed:
        raise ReplayMismatchError(f"{name}: the recorded end does not follow the approved budget")
    if end.get("limit_extended") is not progress.extended or not (
        _is_number(elapsed) and progress.elapsed <= elapsed
    ):
        raise ReplayMismatchError(f"{name}: the recorded end does not match its trials")


def _approved_rerun(progress: _Progress, approved: bool, name: str) -> dict[str, Any] | None:
    """The memory stop whose trial runs next (refused if the owner has not approved it)."""
    if progress.pending_abort is None:
        return progress.rerun
    if not approved:
        raise MemoryAbortPendingError(
            f"{name}: trial {progress.pending_abort['number']} was stopped by the memory "
            "watchdog; it runs again (same settings) only with the owner's approval "
            "(--rerun-memory-aborted)"
        )
    return progress.pending_abort


def _approved_failure(progress: _Progress, approved: bool, name: str) -> int | None:
    """The failed trial the owner approved continuing past (refused without the approval)."""
    if progress.pending_failure is None:
        return None
    if not approved:
        raise FailedTrialPendingError(
            f"{name}: trial {progress.pending_failure['number']} failed "
            f"({progress.pending_failure.get('error')}); the search continues with the "
            "sampler's next proposal only with the owner's approval (--continue-after-failure)"
        )
    return int(progress.pending_failure["number"])


def inspect_search(
    model_type: str,
    strategy: str,
    config: TrainingConfig,
    *,
    folds: int,
    journal: JournalTarget,
    max_trials: int | None = None,
    min_trials: int | None = None,
    time_limit_seconds: float | None = None,
) -> dict[str, Any]:
    """Verify a search's journal without writing anything (Stage B checks every journal this
    way before it writes or trains anything). Raises what a resume would raise."""
    budget = Budget.of(
        config, max_trials=max_trials, min_trials=min_trials, time_limit_seconds=time_limit_seconds
    )
    name = f"{model_type}/{strategy}"
    fingerprint = {
        "environment": journal.environment,
        "search": search_fingerprint(model_type, strategy, config, budget, folds),
    }
    with FileLock(lock_path(journal.path), f"the journal of {name}"):
        contents = read_journal(journal.path)
    check_header(contents, plain(fingerprint), name)
    study = _new_study(config)
    progress = _replay(
        study, contents.entries, model_type, strategy, config, budget, folds, journal.path.name
    )
    _check_terminal(progress, budget, journal.path.name)
    _approved_failure(progress, journal.continue_after_failure, name)
    rerun = None if progress.end else _approved_rerun(progress, journal.rerun_memory_aborted, name)
    if rerun is not None:  # the approved re-run must get exactly the stopped trial's proposal
        trial = study.ask()
        params, choice = suggest(trial, model_type, strategy, config)
        proposed = {
            "number": trial.number,
            "params": plain(params),
            "choice": plain(choice.as_dict()),
            "sampler_state": sampler_state(study.sampler),
        }
        _verify_proposal(proposed, rerun, f"{journal.path.name}, memory stop")
    return {
        "search": name,
        "finished": progress.end is not None,
        "finished_trials": progress.finished_trials,
        "completed": progress.completed,
        "elapsed_seconds": progress.elapsed,
        "cut_off_bytes": len(contents.torn_tail),
        "memory_stop_pending": progress.pending_abort is not None,
        "failed_trial_pending": progress.pending_failure is not None,
    }


# ------------------------------------------------------------------------------- search


def _result(
    model_type: str,
    strategy: str,
    records: list[dict[str, Any]],
    extended: bool,
    elapsed_seconds: float,
    resumes: list[dict[str, Any]],
) -> SearchResult:
    complete = [record for record in records if record["state"] == "complete"]
    if not complete:
        raise SearchFailedError(f"{model_type}/{strategy}: no trial completed")
    best = max(complete, key=_best_key)  # exact-tie rule of fraudguard.evaluation.ties
    return SearchResult(
        model_type=model_type,
        strategy=strategy,
        best_params=best["params"],
        best_choice=best["choice"],
        best_score=best["score"],
        best_fold_scores=best["fold_scores"],
        best_iterations=best["iterations"],
        best_number=best["number"],
        completed=len(complete),
        limit_extended=extended,
        elapsed_seconds=elapsed_seconds,
        trials=records,
        resumes=resumes,
    )


def run_search(
    model_type: str,
    strategy: str,
    config: TrainingConfig,
    evaluate: Evaluate,
    *,
    folds: int,
    max_trials: int | None = None,
    min_trials: int | None = None,
    time_limit_seconds: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    on_trial: Callable[[dict[str, Any]], None] | None = None,
    journal: JournalTarget | None = None,
    code_check: Callable[[], None] | None = None,
) -> SearchResult:
    """Run one search (type x strategy) under the approved budget rules, optionally journaled
    and continued from its journal (protocol A1.12).

    A failed trial is recorded and stops the search (:class:`TrialFailedError`, protocol
    A1.14). ``code_check`` (Stage B passes ``fraudguard.provenance.CodeGuard``, protocol A1.13)
    runs before and after every trial and raises when the code changed: the search stops, its
    recorded trials stay in the journal and the trial that ran during the change is not
    recorded.
    """
    budget = Budget.of(
        config, max_trials=max_trials, min_trials=min_trials, time_limit_seconds=time_limit_seconds
    )
    study = _new_study(config)
    if journal is None:
        return _search(
            study, model_type, strategy, config, evaluate, budget, folds, clock, on_trial,
            _Progress(), None, code_check,
        )  # fmt: skip
    name = f"{model_type}/{strategy}"
    fingerprint = {
        "environment": journal.environment,
        "search": search_fingerprint(model_type, strategy, config, budget, folds),
    }
    with SearchJournal.open(
        journal.path, fingerprint, search=name, allow_existing=journal.resume
    ) as writer:
        progress = _replay(
            study, writer.entries, model_type, strategy, config, budget, folds, journal.path.name
        )
        _check_terminal(progress, budget, journal.path.name)
        if progress.end is not None:  # finished earlier: rebuilt, nothing runs or is written
            result = _result(
                model_type, strategy, progress.records, progress.extended,
                progress.end["elapsed_seconds"], progress.resumes,
            )  # fmt: skip
            if result.best_number != progress.end.get("best_number"):
                raise ReplayMismatchError(f"{name}: the recorded best trial does not match")
            return result
        continued = _approved_failure(progress, journal.continue_after_failure, name)
        progress.pending_failure = None
        rerun = _approved_rerun(progress, journal.rerun_memory_aborted, name)
        approved = None if progress.pending_abort is None else progress.pending_abort["number"]
        progress.rerun, progress.pending_abort = rerun, None
        if writer.existed:
            if code_check is not None:
                code_check()  # checked before the resume is recorded (A1.13)
            writer.begin(
                {
                    "finished_trials": progress.finished_trials,
                    "completed": progress.completed,
                    "elapsed_seconds": progress.elapsed,
                    "rerun_memory_aborted": approved,
                    "continue_after_failure": continued,
                }
            )
            progress.resumes.append(writer.entries[-1])
        return _search(
            study, model_type, strategy, config, evaluate, budget, folds, clock, on_trial,
            progress, writer, code_check,
        )  # fmt: skip


def _search(
    study: Any,
    model_type: str,
    strategy: str,
    config: TrainingConfig,
    evaluate: Evaluate,
    budget: Budget,
    folds: int,
    clock: Callable[[], float],
    on_trial: Callable[[dict[str, Any]], None] | None,
    progress: _Progress,
    writer: SearchJournal | None,
    code_check: Callable[[], None] | None,
) -> SearchResult:
    """The search loop, continuing from ``progress`` (empty for a new search)."""
    from optuna.trial import TrialState

    records = progress.records
    extended = progress.extended
    rerun = progress.rerun
    offset = progress.elapsed
    resumed_at = clock()

    def elapsed() -> float:
        return offset + (clock() - resumed_at)

    while True:
        completed = sum(record["state"] == "complete" for record in records)
        if completed >= budget.max_trials:
            reason = "max_trials"
            break
        elapsed_at_start = elapsed()
        after_limit = elapsed_at_start >= budget.time_limit_seconds
        if after_limit:
            if completed >= budget.min_trials:
                reason = "time_limit"
                break
            extended = True
        if code_check is not None:
            code_check()  # A1.13: no trial starts from code other than the run's commit
        trial = study.ask()
        params, choice = suggest(trial, model_type, strategy, config)
        record: dict[str, Any] = {
            "number": trial.number,
            "params": params,
            "choice": choice.as_dict(),
            "elapsed_at_start": elapsed_at_start,
            "started_after_time_limit": after_limit,
            "sampler_state": sampler_state(study.sampler),
        }
        if rerun is not None:  # the owner-approved re-run of a memory stop
            _verify_proposal(plain(record), rerun, f"{model_type}/{strategy}, memory stop")
            record["rerun_of_memory_stop"] = True
            rerun = None
        trial_started = clock()
        failure: Exception | None = None
        try:
            outcome = evaluate(params, choice)
            if len(outcome.fold_scores) != folds:
                raise ValueError(
                    f"a trial must be scored on all {folds} folds, got {len(outcome.fold_scores)}"
                )
        except MemoryBudgetError as exc:
            study.tell(trial, state=TrialState.FAIL)
            ended = clock()
            record = plain(
                record
                | {
                    "state": "aborted: memory",
                    "error": str(exc),
                    "seconds": ended - trial_started,
                    "elapsed_at_end": offset + (ended - resumed_at),
                }
            )
            if writer is not None:
                writer.append("memory_abort", record=record)
            records.append(record)
            raise
        except Exception as exc:
            failure = exc
        ended = clock()
        if code_check is not None:
            # A1.13: if the code changed while the trial ran, its result may come from two
            # versions of the code; it is not recorded, and the search stops here.
            code_check()
        if failure is not None:
            study.tell(trial, state=TrialState.FAIL)
            record = plain(
                record
                | {
                    "state": "failed",
                    "error": f"{type(failure).__name__}: {failure}",
                    "seconds": ended - trial_started,
                    "elapsed_at_end": offset + (ended - resumed_at),
                }
            )
            if writer is not None:
                writer.append("trial", record=record)
            records.append(record)
            # A1.14: every failed trial stops the search (stop and ask). The record above is
            # discarded and never counted as completed.
            raise TrialFailedError(
                f"{model_type}/{strategy}: trial {record['number']} failed ({record['error']}). "
                "It is recorded and not counted, and the search stopped. It continues with the "
                "sampler's next proposal only with the owner's approval "
                "(--resume --continue-after-failure)."
            ) from failure
        study.tell(trial, outcome.score)
        record |= {
            "state": "complete",
            "score": outcome.score,
            "fold_scores": list(outcome.fold_scores),
            "iterations": list(outcome.iterations),
            "details": outcome.details,
            "seconds": ended - trial_started,
            "elapsed_at_end": offset + (ended - resumed_at),
        }
        if outcome.fold_counts is not None:
            record["fold_counts"] = [list(pair) for pair in outcome.fold_counts]
            record["mean_recall_exact"] = as_text(exact_mean_recall(outcome.fold_counts))
        if outcome.fold_pr_auc is not None:
            record["fold_pr_auc"] = list(outcome.fold_pr_auc)
            record["mean_pr_auc"] = mean_of(outcome.fold_pr_auc)
        record = plain(record)  # exactly what the journal holds and a resume reads back
        if writer is not None:
            writer.append("trial", record=record)
        records.append(record)
        if on_trial is not None:
            on_trial(record)
    elapsed_seconds = elapsed()
    result = _result(model_type, strategy, records, extended, elapsed_seconds, progress.resumes)
    if writer is not None:
        writer.append(
            "end",
            reason=reason,
            completed=result.completed,
            limit_extended=extended,
            elapsed_seconds=elapsed_seconds,
            best_number=result.best_number,
        )
    return result
