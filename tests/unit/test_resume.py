"""Safe resume of Stage B searches (protocol A1.12), on synthetic outcomes only.

No model is trained here and no real data is read: trial outcomes and trial durations are
deterministic functions of the proposed parameters, and time moves only while a "trial" runs,
so an interrupted-and-resumed search can be compared with an uninterrupted one field by field.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
import sys
import time
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from optuna.trial import TrialState

from fraudguard.config import Project
from fraudguard.models import journal as journal_module
from fraudguard.models import tuning
from fraudguard.models.journal import (
    FailedTrialPendingError,
    FileLock,
    FingerprintMismatchError,
    JournalCorruptError,
    JournalError,
    JournalLockedError,
    MemoryAbortPendingError,
    NothingToResumeError,
    ReplayMismatchError,
    ResumeRequiredError,
    SearchJournal,
    canonical_json,
    code_sha256,
    entry_digest,
    environment_fingerprint,
    fingerprint_differences,
    lock_path,
    parse_journal,
    plain,
    read_journal,
)
from fraudguard.models.orchestration import (
    PILOT_JSON,
    RUNS_DIR,
    STAGE_B_JOURNALS,
    run_stage_b,
)
from fraudguard.models.strategies import StrategyChoice
from fraudguard.models.tuning import (
    JournalTarget,
    TrialFailedError,
    TrialOutcome,
    inspect_search,
    run_search,
    sampler_state,
    suggest,
)
from fraudguard.provenance import CodeChangedError, CodeGuard, require_committed_code
from fraudguard.resources import MemoryBudgetError
from fraudguard.training_config import TrainingConfig, load_training_config

ENVIRONMENT: dict[str, Any] = {
    "git_commit": "a" * 40,
    "code_sha256": "c" * 64,
    "libraries": {"optuna": "5.1.0", "xgboost": "2.1.4"},
}
SCENARIOS: dict[str, dict[str, float]] = {
    # stops at the trial cap; trials 10-13 are proposed by TPE from the earlier results
    "trial cap": {"max_trials": 14, "min_trials": 10, "time_limit_seconds": 1e9},
    # stops when the time limit has passed, between the minimum and the cap
    "time limit": {"max_trials": 25, "min_trials": 10, "time_limit_seconds": 2600.0},
    # the time limit passes early and is extended to the minimum of 10 trials
    "extended": {"max_trials": 25, "min_trials": 10, "time_limit_seconds": 500.0},
}
TIME_FIELDS = ("seconds", "elapsed_at_start", "elapsed_at_end")


@pytest.fixture(scope="module")
def config(project: Project) -> TrainingConfig:
    return load_training_config(project)


class Crash(BaseException):
    """A simulated interruption (power loss, kill, Ctrl+C). Not an ``Exception``, so the search
    does not treat it as a failed trial: the process simply stops mid-trial."""


class TrialClock:
    """Time moves only while a trial runs, so elapsed times are exactly reproducible."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def _digest(*parts: Any) -> bytes:
    return hashlib.sha256(canonical_json(list(parts)).encode("ascii")).digest()


def _duration(params: dict[str, Any]) -> float:
    return 100.0 + _digest(params)[0]  # 100-355 "seconds", a whole number


def _outcome(params: dict[str, Any], choice: StrategyChoice) -> TrialOutcome:
    digest = _digest(params, choice.as_dict())
    counts = [(400 + digest[1], 1000), (420 + digest[2], 1200)]
    return TrialOutcome(
        fold_scores=[detected / total for detected, total in counts],
        iterations=[50 + digest[3], 60 + digest[4]],
        details={"marker": int(digest[5])},
        fold_counts=counts,
        fold_pr_auc=[digest[6] / 255, digest[7] / 255],
    )


def _rng_states(study: Any) -> list[tuple]:
    sampler = study.sampler
    return [
        generator.get_state(legacy=True)
        for generator in (sampler._rng.rng, sampler._random_sampler._rng.rng)
    ]


def _same_states(left: list[tuple], right: list[tuple]) -> bool:
    return all(
        a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:]
        for a, b in zip(left, right, strict=True)
    )


def _history(study: Any) -> list[tuple]:
    return [
        (
            t.number,
            t.state.name,
            t.params,
            t.values,
            {k: repr(v) for k, v in t.distributions.items()},
        )
        for t in study.get_trials(deepcopy=False)
    ]


class Evaluator:
    """Deterministic trial outcomes; records every call. ``first`` is the number of the first
    trial this process evaluates (the finished trials of the journal before it)."""

    def __init__(
        self,
        clock: TrialClock,
        *,
        first: int = 0,
        crash_at: int | None = None,
        fail_at: tuple[int, ...] = (),
        memory_at: int | None = None,
        studies: list[Any] | None = None,
    ) -> None:
        self.clock, self.first = clock, first
        self.crash_at, self.fail_at, self.memory_at = crash_at, set(fail_at), memory_at
        self.studies = studies
        self.calls: list[dict[str, Any]] = []
        self.states: list[tuple[int, list[tuple]]] = []

    def __call__(self, params: dict[str, Any], choice: StrategyChoice) -> TrialOutcome:
        number = self.first + len(self.calls)
        self.calls.append({"number": number, "params": plain(params), "choice": choice.as_dict()})
        if self.studies:  # the sampler's full random-number state while this trial runs
            self.states.append((number, _rng_states(self.studies[-1])))
        duration = _duration(params)
        if number == self.crash_at:
            self.clock.now += duration / 2  # lost with the interrupted attempt
            raise Crash(f"interrupted during trial {number}")
        if number == self.memory_at:
            self.clock.now += duration / 4
            raise MemoryBudgetError(f"trial {number} was stopped by the watchdog")
        self.clock.now += duration
        if number in self.fail_at:
            raise RuntimeError(f"fold 2 of trial {number} failed")
        return _outcome(params, choice)


def _run(
    config: TrainingConfig,
    path: Path,
    evaluate: Evaluator,
    *,
    model_type: str = "gradient_boosting",
    strategy: str = "s2",
    environment: dict[str, Any] = ENVIRONMENT,
    resume: bool = False,
    rerun: bool = False,
    cont: bool = False,
    **budget: Any,
) -> tuning.SearchResult:
    target = JournalTarget(
        path, environment, resume=resume, rerun_memory_aborted=rerun,
        continue_after_failure=cont,
    )  # fmt: skip
    return run_search(
        model_type, strategy, config, evaluate, folds=2, clock=evaluate.clock, journal=target,
        **budget,
    )  # fmt: skip


def _interrupt(config: TrainingConfig, path: Path, k: int, **options: Any) -> Evaluator:
    """Run a search that stops abruptly while trial ``k`` is running."""
    fail_at = options.pop("fail_at", ())
    evaluator = Evaluator(TrialClock(), crash_at=k, fail_at=fail_at)
    with pytest.raises(Crash):
        _run(config, path, evaluator, **options)
    return evaluator


def _entries(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _forge(path: Path, entries: list[dict[str, Any]]) -> None:
    """Write entries with every sequence number, chain link and digest recomputed: a
    deliberate forgery that the integrity check alone cannot see."""
    lines, prev = [], None
    for seq, original in enumerate(entries):
        entry = {key: value for key, value in original.items() if key != "digest"}
        entry |= {"seq": seq, "prev": prev}
        entry["digest"] = prev = entry_digest(entry)
        lines.append(canonical_json(entry).encode("ascii") + b"\n")
    path.write_bytes(b"".join(lines))


def _without(records: list[dict[str, Any]], *fields: str) -> list[dict[str, Any]]:
    return [{k: v for k, v in record.items() if k not in fields} for record in records]


# ------------------------------------------------------------- identical continuation


@pytest.mark.parametrize(
    ("scenario", "k", "fail_at", "model_type", "strategy"),
    [
        ("trial cap", 0, (), "gradient_boosting", "s2"),  # nothing finished yet
        ("trial cap", 3, (), "gradient_boosting", "s2"),  # seeded random proposals
        ("trial cap", 10, (), "gradient_boosting", "s2"),  # the first TPE proposal
        ("trial cap", 12, (), "gradient_boosting", "s2"),  # TPE, after TPE trials
        ("trial cap", 11, (), "xgboost", "s1"),  # another type and strategy
        ("time limit", 10, (), "gradient_boosting", "s3"),  # time-limited stop
        ("extended", 6, (), "gradient_boosting", "s2"),  # time limit extended to 10 trials
    ],
)
def test_an_interrupted_search_continues_exactly_like_an_uninterrupted_one(
    config, tmp_path, scenario, k, fail_at, model_type, strategy
) -> None:
    budget = SCENARIOS[scenario] | {"model_type": model_type, "strategy": strategy}
    reference_eval = Evaluator(TrialClock(), fail_at=fail_at)
    reference = _run(config, tmp_path / "reference.jsonl", reference_eval, **budget)
    total = len(reference.trials)
    assert total > k
    if scenario == "time limit":
        assert 10 < reference.completed < 25 and not reference.limit_extended
    if scenario == "extended":
        assert reference.completed == 10 and reference.limit_extended

    path = tmp_path / "interrupted.jsonl"
    first = _interrupt(config, path, k, fail_at=fail_at, **budget)
    second = Evaluator(TrialClock(start=50_000.0), first=k, fail_at=fail_at)
    resumed = _run(config, path, second, resume=True, **budget)

    # Same trial order, parameters, outcomes, sampler states and recorded times, field by field.
    assert resumed.trials == reference.trials
    assert (resumed.best_number, resumed.best_params, resumed.best_choice) == (
        reference.best_number,
        reference.best_params,
        reference.best_choice,
    )
    assert (resumed.best_score, resumed.completed, resumed.limit_extended) == (
        reference.best_score,
        reference.completed,
        reference.limit_extended,
    )
    assert resumed.elapsed_seconds == reference.elapsed_seconds
    # The finished trials were not evaluated again; the unfinished trial k ran again from
    # scratch with the same proposal, and only once more.
    reference_params = [t["params"] for t in reference.trials]
    assert [c["params"] for c in first.calls] == reference_params[: k + 1]
    assert [c["params"] for c in second.calls] == reference_params[k:]
    assert len(resumed.resumes) == 1 and resumed.resumes[0]["finished_trials"] == k
    # The journal holds each trial once, in order, plus the resume record.
    entries = _entries(path)
    numbers = [e["record"]["number"] for e in entries if e["kind"] == "trial"]
    assert numbers == list(range(total))
    assert [e["kind"] for e in entries].count("resume") == 1


def test_the_sampler_state_after_a_resume_is_the_uninterrupted_one(
    config, tmp_path, monkeypatch
) -> None:
    """Not only the same parameters: the sampler's full random-number state at every trial and
    the study's whole history are identical to those of the uninterrupted search."""
    studies: list[Any] = []
    original = tuning._new_study

    def capture(cfg: TrainingConfig) -> Any:
        study = original(cfg)
        studies.append(study)
        return study

    monkeypatch.setattr(tuning, "_new_study", capture)
    budget = SCENARIOS["trial cap"]
    reference_eval = Evaluator(TrialClock(), studies=studies)
    _run(config, tmp_path / "reference.jsonl", reference_eval, **budget)
    reference_study = studies[-1]
    expected = dict(reference_eval.states)

    k = 11  # interrupted in the TPE phase, after a TPE-proposed trial
    path = tmp_path / "run.jsonl"
    first = Evaluator(TrialClock(), crash_at=k, studies=studies)
    with pytest.raises(Crash):
        _run(config, path, first, **budget)
    second = Evaluator(TrialClock(9_999.0), first=k, studies=studies)
    _run(config, path, second, resume=True, **budget)
    resumed_study = studies[-1]

    assert second.states[0][0] == k  # the first trial after the replay
    for number, states in first.states + second.states:
        assert _same_states(states, expected[number]), f"sampler state differs at trial {number}"
    assert _history(resumed_study) == _history(reference_study)
    assert _same_states(_rng_states(resumed_study), _rng_states(reference_study))


def test_a_finished_search_is_rebuilt_without_running_anything(config, tmp_path) -> None:
    budget = SCENARIOS["trial cap"]
    path = tmp_path / "search.jsonl"
    finished = _run(config, path, Evaluator(TrialClock()), **budget)
    before = path.read_bytes()
    idle = Evaluator(TrialClock())
    again = _run(config, path, idle, resume=True, **budget)
    assert idle.calls == [] and path.read_bytes() == before
    assert again.trials == finished.trials and again.best_number == finished.best_number


def test_inspection_verifies_without_writing(config, tmp_path) -> None:
    budget = SCENARIOS["trial cap"]
    path = tmp_path / "search.jsonl"
    _interrupt(config, path, 4, **budget)
    path.write_bytes(path.read_bytes() + b'{"seq":5,"kind":"tri')  # a cut-off write
    before = path.read_bytes()
    status = inspect_search(
        "gradient_boosting", "s2", config, folds=2, **budget,
        journal=JournalTarget(path, ENVIRONMENT, resume=True),
    )  # fmt: skip
    assert path.read_bytes() == before
    assert status == {
        "search": "gradient_boosting/s2",
        "finished": False,
        "finished_trials": 4,
        "completed": 4,
        "elapsed_seconds": status["elapsed_seconds"],
        "cut_off_bytes": len(b'{"seq":5,"kind":"tri'),
        "memory_stop_pending": False,
        "failed_trial_pending": False,
    }
    assert status["elapsed_seconds"] > 0


def test_an_existing_journal_is_never_continued_or_overwritten_without_resume(
    config, tmp_path
) -> None:
    path = tmp_path / "search.jsonl"
    _interrupt(config, path, 3, **SCENARIOS["trial cap"])
    before = path.read_bytes()
    with pytest.raises(ResumeRequiredError):
        _run(config, path, Evaluator(TrialClock()), **SCENARIOS["trial cap"])
    assert path.read_bytes() == before


# ---------------------------------------------------------------- cut-off journals


@pytest.mark.parametrize("cut", ["half a line", "whole line without its newline"])
def test_a_cut_off_last_line_never_counts_as_a_finished_trial(config, tmp_path, cut) -> None:
    budget = SCENARIOS["trial cap"]
    reference_path = tmp_path / "reference.jsonl"
    reference = _run(config, reference_path, Evaluator(TrialClock()), **budget)
    k = 5
    path = tmp_path / "run.jsonl"
    _interrupt(config, path, k, **budget)
    # Simulate a crash while trial k's line was being written. The hardest case: the line is
    # trial k's real record, correctly sequenced, chained and digested, and only its newline
    # is missing. It must still not count.
    last = _entries(path)[-1]
    entry = {
        "seq": last["seq"] + 1,
        "kind": "trial",
        "prev": last["digest"],
        "written_utc": last["written_utc"],
        "record": reference.trials[k],
    }
    entry["digest"] = entry_digest(entry)
    line = canonical_json(entry).encode("ascii")
    torn = line[: len(line) // 2] if cut == "half a line" else line
    path.write_bytes(path.read_bytes() + torn)
    if cut == "whole line without its newline":  # with its newline it would be a valid record
        assert parse_journal(path, path.read_bytes() + b"\n").entries[-1] == entry

    second = Evaluator(TrialClock(), first=k)
    resumed = _run(config, path, second, resume=True, **budget)
    assert second.calls[0]["params"] == reference.trials[k]["params"]  # trial k ran again
    assert resumed.trials == reference.trials
    side = tmp_path / f"run.jsonl.torn-{k + 1}"
    assert side.read_bytes() == torn  # kept, not deleted
    assert resumed.resumes[0]["torn_tail"] == {"bytes": len(torn), "kept_in": side.name}
    read_journal(path)  # the continued journal is whole again


def test_a_journal_cut_off_in_its_first_line_starts_the_search_over(config, tmp_path) -> None:
    budget = SCENARIOS["trial cap"]
    reference = _run(config, tmp_path / "reference.jsonl", Evaluator(TrialClock()), **budget)
    path = tmp_path / "run.jsonl"
    path.write_bytes(b'{"created_utc":"2026-12-22T00:00:00+00:00","digest":"ab')
    resumed = _run(config, path, Evaluator(TrialClock()), resume=True, **budget)
    assert resumed.trials == reference.trials


def test_parsing_separates_complete_lines_from_a_cut_off_tail(tmp_path) -> None:
    contents = parse_journal(tmp_path / "x.jsonl", b"")
    assert contents.entries == [] and contents.torn_tail == b"" and contents.end_offset == 0
    contents = parse_journal(tmp_path / "x.jsonl", b'{"partial')
    assert contents.entries == [] and contents.torn_tail == b'{"partial'
    with pytest.raises(JournalCorruptError):
        parse_journal(tmp_path / "x.jsonl", b"\n")  # an empty complete line


# ------------------------------------------------------------------- refusals


def _corrupt(data: bytes, how: str) -> bytes:
    lines = data.split(b"\n")[:-1]
    if how == "edited value":
        entry = json.loads(lines[2])
        entry["record"]["score"] = 0.99
        lines[2] = canonical_json(entry).encode("ascii")
    elif how == "edited, own digest recomputed":
        entry = json.loads(lines[2])
        entry["record"]["score"] = 0.99
        entry["digest"] = entry_digest(entry)
        lines[2] = canonical_json(entry).encode("ascii")
    elif how == "deleted line":
        del lines[2]
    elif how == "swapped lines":
        lines[2], lines[3] = lines[3], lines[2]
    elif how == "garbage line":
        lines[2] = b"this is not a journal record"
    elif how == "reformatted line":
        lines[2] = json.dumps(json.loads(lines[2]), separators=(", ", ": ")).encode("ascii")
    elif how == "windows line endings":
        return b"".join(line + b"\r\n" for line in lines)
    elif how == "damaged last complete line":
        lines[-1] = lines[-1].replace(b'"state":"complete"', b'"state":"complote"')
    elif how == "edited header":
        entry = json.loads(lines[0])
        entry["created_utc"] = "2000-01-01T00:00:00+00:00"
        lines[0] = canonical_json(entry).encode("ascii")
    elif how == "non-ASCII bytes":
        lines[2] = lines[2].replace(b"complete", "complète".encode())
    return b"".join(line + b"\n" for line in lines)


@pytest.mark.parametrize(
    "how",
    [
        "edited value",
        "edited, own digest recomputed",
        "deleted line",
        "swapped lines",
        "garbage line",
        "reformatted line",
        "windows line endings",
        "damaged last complete line",
        "edited header",
        "non-ASCII bytes",
    ],
)
def test_a_modified_or_damaged_journal_is_refused(config, tmp_path, how) -> None:
    budget = SCENARIOS["trial cap"]
    path = tmp_path / "search.jsonl"
    _interrupt(config, path, 5, **budget)
    path.write_bytes(_corrupt(path.read_bytes(), how))
    before = path.read_bytes()
    idle = Evaluator(TrialClock())
    with pytest.raises(JournalCorruptError):
        _run(config, path, idle, resume=True, **budget)
    assert path.read_bytes() == before and idle.calls == []


@pytest.mark.parametrize(
    ("forgery", "error", "message"),
    [
        ("sampler state", ReplayMismatchError, "random-number state"),
        ("parameters", ReplayMismatchError, "proposed"),
        ("strategy choice", ReplayMismatchError, "proposed"),
        ("trial number", JournalCorruptError, "was due"),
        ("time-limit flag", JournalCorruptError, "time-limit flag"),
    ],
)
def test_a_forged_journal_is_caught_by_the_replay(config, tmp_path, forgery, error, message):
    """Even with every digest recomputed, the replayed sampler must reproduce the record."""
    budget = SCENARIOS["trial cap"]
    path = tmp_path / "search.jsonl"
    _interrupt(config, path, 6, **budget)
    entries = _entries(path)
    record = entries[3]["record"]  # trial 2
    if forgery == "sampler state":
        record["sampler_state"] = hashlib.sha256(b"another state").hexdigest()
    elif forgery == "parameters":
        record["params"]["learning_rate"] = 0.05
    elif forgery == "strategy choice":
        record["choice"]["class_weighting"] = "balanced"
    elif forgery == "trial number":
        record["number"] = 7
    elif forgery == "time-limit flag":
        record["started_after_time_limit"] = True
    _forge(path, entries)
    before = path.read_bytes()
    idle = Evaluator(TrialClock())
    with pytest.raises(error, match=message):
        _run(config, path, idle, resume=True, **budget)
    assert path.read_bytes() == before and idle.calls == []


def test_a_trial_the_budget_rule_would_not_have_started_is_refused(config, tmp_path) -> None:
    """A journal whose trials go past its own recorded budget (here forged: 14 trials under a
    recorded cap of 12) cannot have come from the approved rule."""
    path = tmp_path / "search.jsonl"
    _run(config, path, Evaluator(TrialClock()), **SCENARIOS["trial cap"])
    entries = [e for e in _entries(path) if e["kind"] != "end"]
    entries[0]["fingerprint"]["search"]["budget"]["max_trials"] = 12
    _forge(path, entries)
    budget = SCENARIOS["trial cap"] | {"max_trials": 12}
    with pytest.raises(ReplayMismatchError, match="approved budget"):
        _run(config, path, Evaluator(TrialClock()), resume=True, **budget)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("completed", 13),
        ("reason", "time_limit"),
        ("limit_extended", True),
        ("elapsed_seconds", None),
    ],
)
def test_a_recorded_end_that_does_not_follow_the_budget_is_refused(
    config, tmp_path, field, value
) -> None:
    path = tmp_path / "search.jsonl"
    _run(config, path, Evaluator(TrialClock()), **SCENARIOS["trial cap"])
    entries = _entries(path)
    assert entries[-1]["kind"] == "end"
    entries[-1][field] = value
    _forge(path, entries)
    with pytest.raises(ReplayMismatchError, match="recorded end"):
        _run(config, path, Evaluator(TrialClock()), resume=True, **SCENARIOS["trial cap"])


def _changed_search(config: TrainingConfig, change: str) -> tuple[TrainingConfig, dict[str, Any]]:
    """A configuration or budget with one search setting changed."""
    budget: dict[str, Any] = dict(SCENARIOS["trial cap"])
    if change == "sampler seed":
        return config.model_copy(
            update={"tuning": config.tuning.model_copy(update={"seed": 7})}
        ), budget
    if change == "search space":
        settings = config.model_types["gradient_boosting"]
        space = dict(settings.search_space)
        space["max_depth"] = space["max_depth"].model_copy(update={"high": 6.0})
        types = dict(config.model_types) | {
            "gradient_boosting": settings.model_copy(update={"search_space": space})
        }
        return config.model_copy(update={"model_types": types}), budget
    if change == "strategy options":
        s2 = config.strategies.s2_full_data.model_copy(
            update={"class_weighting_options": ("none", "balanced")}
        )
        strategies = config.strategies.model_copy(update={"s2_full_data": s2})
        return config.model_copy(update={"strategies": strategies}), budget
    if change == "trial budget":
        return config, budget | {"max_trials": 15}
    if change == "time limit":
        return config, budget | {"time_limit_seconds": 2700.0}
    if change == "training threads":
        return config.model_copy(update={"threads": 4}), budget
    raise ValueError(change)


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ("sampler seed", "search.sampler.seed"),
        ("search space", "search.type_settings.search_space.max_depth.high"),
        ("strategy options", "search.strategy_settings.class_weighting_options"),
        ("trial budget", "search.budget.max_trials"),
        ("time limit", "search.budget.time_limit_seconds"),
        ("training threads", "search.threads"),
    ],
)
def test_changed_search_settings_never_reuse_old_results(config, tmp_path, change, field) -> None:
    path = tmp_path / "search.jsonl"
    _interrupt(config, path, 4, **SCENARIOS["trial cap"])
    before = path.read_bytes()
    changed, budget = _changed_search(config, change)
    idle = Evaluator(TrialClock())
    with pytest.raises(FingerprintMismatchError, match=field.replace(".", r"\.")):
        _run(changed, path, idle, resume=True, **budget)
    assert path.read_bytes() == before and idle.calls == []


@pytest.fixture
def setup_project(data_project: Project) -> Project:
    """A synthetic project with the files the environment fingerprint hashes."""
    root = data_project.root
    (root / "uv.lock").write_text("stand-in lockfile\n", encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\nname = 'stand-in'\n", encoding="utf-8")
    (root / "dvc.yaml").write_text("stages: {}\n", encoding="utf-8")
    return data_project


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ("commit", "environment.git_commit"),
        ("source code", "environment.code_sha256"),
        ("configuration", "environment.files_sha256.configs/training.yaml"),
        ("lockfile", "environment.files_sha256.uv.lock"),
        ("data", "environment.dataset.processed_sha256"),
        ("library version", "environment.libraries.xgboost"),
        ("python", "environment.python"),
        ("shortlist", "environment.stage_b_shortlist"),
    ],
)
def test_a_changed_setup_never_reuses_old_results(
    config, setup_project, monkeypatch, change, field
) -> None:
    project = setup_project
    monkeypatch.setattr(journal_module, "head_commit", lambda root: "1" * 40)
    shortlist = ["gradient_boosting", "xgboost"]
    environment = environment_fingerprint(project, shortlist=shortlist)
    path = project.path(STAGE_B_JOURNALS / "gradient_boosting__s2.jsonl")
    _interrupt(config, path, 4, environment=environment, **SCENARIOS["trial cap"])
    before = path.read_bytes()

    if change == "commit":
        monkeypatch.setattr(journal_module, "head_commit", lambda root: "2" * 40)
    elif change == "source code":
        monkeypatch.setattr(journal_module, "code_sha256", lambda: "0" * 64)
    elif change == "configuration":
        with project.path("configs/training.yaml").open("a", encoding="utf-8") as handle:
            handle.write("# edited after the interruption\n")
    elif change == "lockfile":
        project.path("uv.lock").write_text("another lockfile\n", encoding="utf-8")
    elif change == "data":
        parquet = project.path(project.data.dataset.processed_path)
        frame = pd.read_parquet(parquet)
        frame.loc[0, "income"] = frame.loc[0, "income"] + 0.1
        frame.to_parquet(parquet, index=False)
    elif change == "library version":
        versions = journal_module.journal_libraries() | {"xgboost": "9.9.9"}
        monkeypatch.setattr(journal_module, "journal_libraries", lambda: versions)
    elif change == "python":
        monkeypatch.setattr(journal_module.platform, "python_version", lambda: "3.99.0")
    elif change == "shortlist":
        shortlist = ["gradient_boosting", "catboost"]
    changed = environment_fingerprint(project, shortlist=shortlist)
    assert fingerprint_differences(environment, changed) == [field.removeprefix("environment.")]

    idle = Evaluator(TrialClock())
    with pytest.raises(FingerprintMismatchError, match=field.replace(".", r"\.")):
        _run(config, path, idle, environment=changed, resume=True, **SCENARIOS["trial cap"])
    assert path.read_bytes() == before and idle.calls == []


def test_the_code_fingerprint_follows_every_source_file(tmp_path) -> None:
    package = tmp_path / "package"
    (package / "sub").mkdir(parents=True)
    (package / "a.py").write_text("x = 1\n", encoding="utf-8")
    (package / "sub" / "b.py").write_text("y = 2\n", encoding="utf-8")
    before = code_sha256(package)
    (package / "sub" / "b.py").write_text("y = 3\n", encoding="utf-8")
    assert code_sha256(package) != before
    (package / "sub" / "b.py").write_text("y = 2\n", encoding="utf-8")
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "a.cpython-311.pyc").write_bytes(b"compiled")
    assert code_sha256(package) == before  # compiled caches are not source


def test_a_journal_of_another_search_is_refused(config, tmp_path) -> None:
    path = tmp_path / "search.jsonl"
    _interrupt(config, path, 3, **SCENARIOS["trial cap"])
    with pytest.raises(FingerprintMismatchError, match="belongs to search"):
        _run(
            config,
            path,
            Evaluator(TrialClock()),
            strategy="s3",
            resume=True,
            **SCENARIOS["trial cap"],
        )


# ------------------------------------------------- code check per trial (A1.13)


class Guard:
    """Stand-in for the code check. In a new search, calls 2k and 2k + 1 are the checks
    before and after trial k; from call ``change_at`` on, the code has changed."""

    def __init__(self, change_at: int | None = None) -> None:
        self.change_at, self.calls = change_at, 0

    def __call__(self) -> None:
        call, self.calls = self.calls, self.calls + 1
        if self.change_at is not None and call >= self.change_at:
            raise CodeChangedError(f"the code changed (check {call})")


def _recorded(path: Path) -> list[int]:
    return [e["record"]["number"] for e in _entries(path) if e["kind"] == "trial"]


def test_the_code_is_checked_before_and_after_every_trial(config, tmp_path) -> None:
    guard = Guard()
    result = _run(
        config, tmp_path / "search.jsonl", Evaluator(TrialClock()), code_check=guard,
        **SCENARIOS["trial cap"],
    )  # fmt: skip
    assert guard.calls == 2 * len(result.trials)


@pytest.mark.parametrize("when", ["before trial k", "during trial k", "during failed trial k"])
def test_a_code_change_stops_the_search_and_never_mixes_versions(config, tmp_path, when) -> None:
    budget = SCENARIOS["trial cap"]
    k = 6
    failing = when == "during failed trial k"
    fail_at = (k,) if failing else ()
    reference_path = tmp_path / "reference.jsonl"
    if failing:  # a failed trial stops the search (A1.14)
        with pytest.raises(TrialFailedError):
            _run(config, reference_path, Evaluator(TrialClock(), fail_at=fail_at), **budget)
    else:
        _run(config, reference_path, Evaluator(TrialClock()), **budget)
    reference = [e["record"] for e in _entries(reference_path) if e["kind"] == "trial"]
    path = tmp_path / "run.jsonl"
    first = Evaluator(TrialClock(), fail_at=fail_at)
    guard = Guard(change_at=2 * k if when == "before trial k" else 2 * k + 1)
    with pytest.raises(CodeChangedError):
        _run(config, path, first, code_check=guard, **budget)
    ran = [call["number"] for call in first.calls]
    assert ran == (list(range(k)) if when == "before trial k" else list(range(k + 1)))
    assert _recorded(path) == list(range(k))  # trial k (if it ran) is not recorded
    # Back on the original code, the search continues as if nothing had happened: trial k runs
    # again (and, if it fails again, is recorded and stops the search).
    second = Evaluator(TrialClock(), first=k, fail_at=fail_at)
    if failing:
        with pytest.raises(TrialFailedError):
            _run(config, path, second, resume=True, code_check=Guard(), **budget)
    else:
        _run(config, path, second, resume=True, code_check=Guard(), **budget)
    assert [e["record"] for e in _entries(path) if e["kind"] == "trial"] == reference
    assert second.calls[0]["params"] == reference[k]["params"]


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=FraudGuard tests", "-c", "user.email=tests@example.invalid", *args],
        cwd=root, check=True, capture_output=True, text=True,
    )  # fmt: skip


def test_the_real_code_check_stops_when_a_source_file_changes_mid_trial(
    config, project, tmp_path
) -> None:
    """End to end with git: a source file edited while trial 3 runs stops the search, trial 3
    is not recorded, and the search continues only after the edit is undone."""
    root = tmp_path / "repo"
    for relative in ("src/fraudguard/module.py", "configs/training.yaml", "pyproject.toml",
                     "uv.lock", "dvc.yaml"):  # fmt: skip
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text("x = 1\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "initial")
    repo = dataclasses.replace(project, root=root)
    guard = CodeGuard(repo, require_committed_code(repo))
    source = root / "src" / "fraudguard" / "module.py"

    class EditingEvaluator(Evaluator):
        def __call__(self, params, choice):
            if self.first + len(self.calls) == 3:
                source.write_text("x = 2  # edited during the run\n", encoding="utf-8")
            return super().__call__(params, choice)

    budget = SCENARIOS["trial cap"]
    reference = _run(config, tmp_path / "reference.jsonl", Evaluator(TrialClock()), **budget)
    path = tmp_path / "run.jsonl"
    with pytest.raises(CodeChangedError, match=r"src/fraudguard/module\.py"):
        _run(config, path, EditingEvaluator(TrialClock()), code_check=guard, **budget)
    assert _recorded(path) == [0, 1, 2]
    with pytest.raises(CodeChangedError):  # still changed: the search does not continue
        _run(config, path, Evaluator(TrialClock(), first=3), resume=True, code_check=guard,
             **budget)  # fmt: skip
    assert _recorded(path) == [0, 1, 2]
    _git(root, "checkout", "--", "src/fraudguard/module.py")  # back to the original commit
    resumed = _run(
        config, path, Evaluator(TrialClock(), first=3), resume=True, code_check=guard, **budget
    )
    assert resumed.trials == reference.trials


# --------------------------------------------------------- failures and memory stops


def test_a_memory_stop_runs_again_only_with_the_owners_approval(config, tmp_path) -> None:
    budget = SCENARIOS["trial cap"]
    reference = _run(config, tmp_path / "reference.jsonl", Evaluator(TrialClock()), **budget)
    path = tmp_path / "run.jsonl"
    stopped = Evaluator(TrialClock(), memory_at=4)
    with pytest.raises(MemoryBudgetError):
        _run(config, path, stopped, **budget)
    before = path.read_bytes()

    with pytest.raises(MemoryAbortPendingError, match="owner's approval"):
        _run(config, path, Evaluator(TrialClock()), resume=True, **budget)
    assert path.read_bytes() == before

    approved = Evaluator(TrialClock(), first=4)
    result = _run(config, path, approved, resume=True, rerun=True, **budget)
    assert approved.calls[0]["params"] == stopped.calls[4]["params"]  # same trial, same settings
    states = [t["state"] for t in result.trials]
    assert states.count("aborted: memory") == 1  # kept for the record
    rerun = [t for t in result.trials if t["state"] != "aborted: memory"]
    assert rerun[4]["rerun_of_memory_stop"] is True
    assert _without(rerun, "rerun_of_memory_stop") == reference.trials
    assert result.best_number == reference.best_number
    assert result.resumes[0]["rerun_memory_aborted"] == 4

    idle = Evaluator(TrialClock())  # the finished journal replays the stop and the approval
    again = _run(config, path, idle, resume=True, **budget)
    assert idle.calls == [] and again.trials == result.trials


# ------------------------------------------------- failed trials: stop and ask (A1.14)


def _oracle(
    config: TrainingConfig, model_type: str, strategy: str, total: int, fail_at: set[int]
) -> tuple[list[dict[str, Any]], Any]:
    """An independent reconstruction of the sampler order: a plain Optuna loop with the same
    seed, told FAIL for the trials in ``fail_at`` and the synthetic outcome for the others."""
    study = tuning._new_study(config)
    proposals = []
    for _ in range(total):
        trial = study.ask()
        params, choice = suggest(trial, model_type, strategy, config)
        proposals.append(
            {
                "number": trial.number,
                "params": plain(params),
                "choice": plain(choice.as_dict()),
                "sampler_state": sampler_state(study.sampler),
            }
        )
        if trial.number in fail_at:
            study.tell(trial, state=TrialState.FAIL)
        else:
            study.tell(trial, _outcome(params, choice).score)
    return proposals, study


def _run_with_approvals(
    config: TrainingConfig, path: Path, fail_at: tuple[int, ...], **options: Any
) -> tuple[tuning.SearchResult, list[Evaluator], list[int]]:
    """Start a search; after every stop at a failed trial, continue it with the owner's
    approval in a new process (a new clock and evaluator) until it finishes."""
    evaluators: list[Evaluator] = []
    stops: list[int] = []
    first, resume = 0, False
    while True:
        evaluator = Evaluator(TrialClock(1000.0 + 50_000 * len(evaluators)), first=first,
                              fail_at=fail_at)  # fmt: skip
        evaluators.append(evaluator)
        try:
            result = _run(config, path, evaluator, resume=resume, cont=resume, **options)
        except TrialFailedError:
            stops.append(evaluator.first + len(evaluator.calls) - 1)
            first, resume = stops[-1] + 1, True
            continue
        return result, evaluators, stops


@pytest.mark.parametrize("k", [0, 4, 12])
def test_a_failed_trial_is_recorded_not_counted_and_stops_the_search(config, tmp_path, k) -> None:
    budget = SCENARIOS["trial cap"]
    path = tmp_path / "search.jsonl"
    evaluator = Evaluator(TrialClock(), fail_at=(k,))
    with pytest.raises(TrialFailedError, match=f"trial {k} failed"):
        _run(config, path, evaluator, **budget)
    assert [call["number"] for call in evaluator.calls] == list(range(k + 1))  # nothing after
    entries = _entries(path)
    records = [e["record"] for e in entries if e["kind"] == "trial"]
    assert [r["number"] for r in records] == list(range(k + 1))
    failed = records[-1]
    assert failed["state"] == "failed" and "score" not in failed
    assert failed["error"] == f"RuntimeError: fold 2 of trial {k} failed"
    assert entries[-1]["kind"] == "trial"  # stopped, not finished: no end record
    status = inspect_search(
        "gradient_boosting", "s2", config, folds=2, **budget,
        journal=JournalTarget(path, ENVIRONMENT, resume=True, continue_after_failure=True),
    )  # fmt: skip
    assert (status["completed"], status["finished_trials"]) == (k, k + 1)  # failed: not counted
    assert status["failed_trial_pending"] and not status["finished"]


def test_a_failed_trial_is_continued_past_only_with_explicit_approval(config, tmp_path) -> None:
    budget = SCENARIOS["trial cap"]
    path = tmp_path / "search.jsonl"
    with pytest.raises(TrialFailedError):
        _run(config, path, Evaluator(TrialClock(), fail_at=(4,)), **budget)
    before = path.read_bytes()
    for wrong in ({}, {"rerun": True}):  # no approval, or the approval for a memory stop
        idle = Evaluator(TrialClock(), first=5)
        with pytest.raises(FailedTrialPendingError, match="continue-after-failure"):
            _run(config, path, idle, resume=True, **wrong, **budget)
        assert path.read_bytes() == before and idle.calls == []
    with pytest.raises(FailedTrialPendingError):
        inspect_search(
            "gradient_boosting", "s2", config, folds=2, **budget,
            journal=JournalTarget(path, ENVIRONMENT, resume=True),
        )  # fmt: skip


@pytest.mark.parametrize(
    ("scenario", "fail_at", "model_type", "strategy"),
    [
        ("trial cap", (0,), "gradient_boosting", "s2"),  # the very first trial
        ("trial cap", (4,), "gradient_boosting", "s2"),  # before the 10th trial (random phase)
        ("trial cap", (12,), "gradient_boosting", "s2"),  # TPE phase
        ("trial cap", (13,), "gradient_boosting", "s2"),  # the attempt that would reach the cap
        ("trial cap", (3, 8), "xgboost", "s1"),  # two failures, one approval each
        ("extended", (4,), "gradient_boosting", "s2"),  # before the 10th, time limit passed
        ("time limit", (9,), "gradient_boosting", "s3"),  # before the 10th, time-limited stop
    ],
)
def test_an_approved_search_goes_on_with_the_next_proposal_and_keeps_its_time(
    config, tmp_path, monkeypatch, scenario, fail_at, model_type, strategy
) -> None:
    studies: list[Any] = []
    original = tuning._new_study
    monkeypatch.setattr(
        tuning, "_new_study", lambda cfg: studies.append(original(cfg)) or studies[-1]
    )
    budget = SCENARIOS[scenario]
    path = tmp_path / "search.jsonl"
    result, evaluators, stops = _run_with_approvals(
        config, path, fail_at, model_type=model_type, strategy=strategy, **budget
    )
    records = result.trials
    total = len(records)

    # Every failure stopped the search; each needed its own approval, recorded in the journal.
    assert stops == list(fail_at)
    approvals = [e["continue_after_failure"] for e in _entries(path) if e["kind"] == "resume"]
    assert approvals == list(fail_at)
    # Failed trials are recorded and never counted as completed.
    assert [r["number"] for r in records if r["state"] == "failed"] == list(fail_at)
    assert result.completed == total - len(fail_at)
    # No trial ran twice (the failed one was not repeated) and no parameter changed: the trials
    # are the sampler's own sequence, failed trials told as failed, as an independent plain
    # Optuna loop reconstructs it (with a failure before the 10th completed trial, the seeded
    # random phase lasts one trial longer).
    calls = [call for evaluator in evaluators for call in evaluator.calls]
    assert [call["number"] for call in calls] == list(range(total))
    assert [call["params"] for call in calls] == [r["params"] for r in records]
    oracle, oracle_study = _oracle(config, model_type, strategy, total, set(fail_at))
    assert [
        {key: r[key] for key in ("number", "params", "choice", "sampler_state")} for r in records
    ] == oracle
    assert _history(studies[-1]) == _history(oracle_study)
    assert _same_states(_rng_states(studies[-1]), _rng_states(oracle_study))
    # The search time accumulates across every stop: each trial starts when the one before it
    # ended, nothing is reset, and failed trials' time counts.
    assert records[0]["elapsed_at_start"] == 0
    for previous, current in pairwise(records):
        assert current["elapsed_at_start"] == previous["elapsed_at_end"]
    assert result.elapsed_seconds == sum(_duration(r["params"]) for r in records)
    # The approved budget counts completed trials only.
    if scenario == "trial cap":
        assert result.completed == budget["max_trials"] and not result.limit_extended
    elif scenario == "extended":
        assert result.completed == budget["min_trials"] and result.limit_extended
    else:
        assert result.elapsed_seconds >= budget["time_limit_seconds"]
        assert budget["min_trials"] <= result.completed < budget["max_trials"]
    # A later resume replays the failures and approvals and runs nothing.
    idle = Evaluator(TrialClock())
    again = _run(config, path, idle, resume=True, model_type=model_type, strategy=strategy,
                 **budget)  # fmt: skip
    assert idle.calls == [] and again.trials == result.trials


def test_an_approval_continues_past_one_failed_trial_only(config, tmp_path) -> None:
    budget = SCENARIOS["trial cap"]
    path = tmp_path / "search.jsonl"
    with pytest.raises(TrialFailedError, match="trial 3 failed"):
        _run(config, path, Evaluator(TrialClock(), fail_at=(3, 6)), **budget)
    second = Evaluator(TrialClock(), first=4, fail_at=(3, 6))
    with pytest.raises(TrialFailedError, match="trial 6 failed"):  # stops again at the next one
        _run(config, path, second, resume=True, cont=True, **budget)
    assert [call["number"] for call in second.calls] == [4, 5, 6]
    with pytest.raises(FailedTrialPendingError):  # the first approval does not cover trial 6
        _run(config, path, Evaluator(TrialClock(), first=7), resume=True, **budget)


@pytest.mark.parametrize(
    "forgery", ["approval of another trial", "trial after an unapproved failure"]
)
def test_a_forged_approval_is_refused(config, tmp_path, forgery) -> None:
    budget = SCENARIOS["trial cap"]
    path = tmp_path / "search.jsonl"
    result, _, _ = _run_with_approvals(config, path, (4,), **budget)
    entries = [e for e in _entries(path) if e["kind"] != "end"]
    resume_at = next(i for i, e in enumerate(entries) if e["kind"] == "resume")
    if forgery == "approval of another trial":
        entries[resume_at]["continue_after_failure"] = 3
    else:
        del entries[resume_at]
    _forge(path, entries)
    with pytest.raises(JournalCorruptError, match="failed trial"):
        _run(config, path, Evaluator(TrialClock()), resume=True, cont=True, **budget)
    assert result.completed == budget["max_trials"]


# ------------------------------------------------------------------------- locks

_OPEN_JOURNAL = """
import json, sys
from pathlib import Path
from fraudguard.models.journal import JournalLockedError, SearchJournal
path, fingerprint = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text("utf-8"))
try:
    journal = SearchJournal.open(path, fingerprint, search=sys.argv[3], allow_existing=True)
except JournalLockedError:
    sys.exit(3)
journal.close()
"""

_HOLD_LOCK = """
import sys, time
from pathlib import Path
from fraudguard.models.journal import FileLock
lock = FileLock(Path(sys.argv[1]), "test").acquire()
print("locked", flush=True)
time.sleep(120)
"""


def _python(code: str, *args: Any) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code, *map(str, args)], capture_output=True, timeout=180
    )


def test_two_processes_never_write_the_same_journal(tmp_path) -> None:
    path = tmp_path / "search.jsonl"
    fingerprint = {"environment": ENVIRONMENT, "search": {"search": "x/s2"}}
    fingerprint_file = tmp_path / "fingerprint.json"
    fingerprint_file.write_text(json.dumps(fingerprint), encoding="utf-8")
    with SearchJournal.open(path, fingerprint, search="x/s2", allow_existing=False):
        other = _python(_OPEN_JOURNAL, path, fingerprint_file, "x/s2")
        assert other.returncode == 3, other.stderr.decode()
        with pytest.raises(JournalLockedError):  # a second writer in this process, too
            SearchJournal.open(path, fingerprint, search="x/s2", allow_existing=True)
    released = _python(_OPEN_JOURNAL, path, fingerprint_file, "x/s2")
    assert released.returncode == 0, released.stderr.decode()


def test_the_lock_of_a_killed_process_is_released(tmp_path) -> None:
    lock_file = lock_path(tmp_path / "search.jsonl")
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD_LOCK, str(lock_file)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "locked"
        with pytest.raises(JournalLockedError):
            FileLock(lock_file, "test").acquire()
    finally:
        holder.kill()
        holder.wait(timeout=60)
    deadline = time.monotonic() + 10
    while True:  # the operating system releases the lock of a dead process
        try:
            FileLock(lock_file, "test").acquire().release()
            break
        except JournalLockedError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.2)


# ------------------------------------------------------------------------ Stage B


def _pilot(project: Project, hours: dict[str, float]) -> None:
    path = project.path(PILOT_JSON)
    path.parent.mkdir(parents=True, exist_ok=True)
    per_type = {name: value * 3600 for name, value in hours.items()}
    path.write_text(json.dumps({"budget": {"stage_b_per_type_seconds": per_type}}), "utf-8")


def _stage_b_runner(crash_at_call: int | None = None, fail_at_call: int | None = None):
    """Stand-in for the trial job: deterministic fold metrics from the trial's settings."""
    calls: list[str] = []

    def runner(target, spec, label):
        calls.append(label)
        if crash_at_call is not None and len(calls) == crash_at_call:
            raise Crash(label)
        if fail_at_call is not None and len(calls) == fail_at_call:
            raise RuntimeError(f"the trial job of {label} failed")
        digest = _digest(spec["model_type"], spec["params"], spec["choice"])
        folds = []
        for number, total in ((1, 1000), (2, 1200)):
            detected = 300 + digest[number]
            metrics = {
                "recall_at_fpr": detected / total,
                "detected_fraud": detected,
                "eval_fraud": total,
                "pr_auc": digest[number + 2] / 255,
            }
            folds.append({"fold": number, "metrics": metrics, "iterations": None})
        return {"folds": folds}

    return runner, calls


def test_an_interrupted_stage_b_resumes_to_the_uninterrupted_result(setup_project) -> None:
    project = setup_project
    config = load_training_config(project)
    _pilot(project, {"logistic_regression": 0.1, "lightgbm": 0.2})
    shortlist = ["logistic_regression", "lightgbm"]
    overrides = {"max_trials": 3, "min_trials": 1}
    runner, _ = _stage_b_runner()
    reference = run_stage_b(project, config, shortlist, runner=runner, search_overrides=overrides)
    journals = project.path(STAGE_B_JOURNALS)
    journals.rename(journals.with_name("stage_b_reference"))  # "move them away to start over"

    crashing, _ = _stage_b_runner(crash_at_call=5)  # search 2 (logistic_regression/s2), trial 1
    with pytest.raises(Crash):
        run_stage_b(project, config, shortlist, runner=crashing, search_overrides=overrides)
    checkpoint = project.path("reports/models/stage_b_checkpoint.json").read_bytes()
    run_log = project.path(RUNS_DIR / "stage_b.json").read_bytes()
    journal_bytes = {p.name: p.read_bytes() for p in journals.glob("*.jsonl")}
    assert set(journal_bytes) == {"logistic_regression__s1.jsonl", "logistic_regression__s2.jsonl"}

    with pytest.raises(ResumeRequiredError):
        run_stage_b(project, config, shortlist, runner=runner, search_overrides=overrides)
    with pytest.raises(FingerprintMismatchError, match="stage_b_shortlist"):
        run_stage_b(
            project, config, ["logistic_regression", "xgboost"], runner=runner,
            search_overrides=overrides, resume=True,
        )  # fmt: skip
    with pytest.raises(JournalError, match="no search ended with a memory stop"):
        run_stage_b(
            project, config, shortlist, runner=runner, search_overrides=overrides,
            resume=True, rerun_memory_aborted=True,
        )  # fmt: skip
    with FileLock(journals / "stage_b.lock", "Stage B"), pytest.raises(JournalLockedError):
        run_stage_b(project, config, shortlist, runner=runner, search_overrides=overrides)
    # None of the refusals wrote anything.
    assert project.path("reports/models/stage_b_checkpoint.json").read_bytes() == checkpoint
    assert project.path(RUNS_DIR / "stage_b.json").read_bytes() == run_log
    assert {p.name: p.read_bytes() for p in journals.glob("*.jsonl")} == journal_bytes

    resumed_runner, resumed_calls = _stage_b_runner()
    resumed = run_stage_b(
        project, config, shortlist, runner=resumed_runner, search_overrides=overrides,
        resume=True,
    )  # fmt: skip
    assert len(resumed_calls) == 6 * 3 - 4  # four trials had finished; trial 1 of search 2 reran
    for job, search in reference["searches"].items():
        again = resumed["searches"][job]
        assert _without(again["trials"], *TIME_FIELDS) == _without(search["trials"], *TIME_FIELDS)
        assert again["best_number"] == search["best_number"]
    assert resumed["finalists"] == reference["finalists"]
    assert resumed["journals"]["resumed"]
    verified = resumed["journals"]["verified_before_start"]
    assert verified["logistic_regression/s1"]["finished"]
    assert verified["logistic_regression/s2"]["finished_trials"] == 1
    log = json.loads(project.path(RUNS_DIR / "stage_b.json").read_text("utf-8"))
    assert set(log["status"].values()) == {"ok"} and len(log["previous_attempts"]) == 1
    assert "Continued from their journals" in project.path("reports/models/tuning.md").read_text(
        "utf-8"
    )


def test_stage_b_stops_on_a_code_change_and_keeps_its_finished_trials(setup_project) -> None:
    project = setup_project
    config = load_training_config(project)
    _pilot(project, {"logistic_regression": 0.1, "lightgbm": 0.2})
    shortlist = ["logistic_regression", "lightgbm"]
    overrides = {"max_trials": 3, "min_trials": 1}
    runner, _ = _stage_b_runner()
    reference = run_stage_b(project, config, shortlist, runner=runner, search_overrides=overrides)
    journals = project.path(STAGE_B_JOURNALS)
    journals.rename(journals.with_name("stage_b_reference"))

    # Checks 0-5 belong to the three trials of search 1, 6-7 to trial 0 of search 2; the code
    # changes before trial 1 of search 2 starts.
    with pytest.raises(CodeChangedError):
        run_stage_b(
            project, config, shortlist, runner=runner, search_overrides=overrides,
            code_check=Guard(change_at=8),
        )  # fmt: skip
    log = json.loads(project.path(RUNS_DIR / "stage_b.json").read_text("utf-8"))
    assert log["status"]["logistic_regression/s1"] == "ok"
    assert log["status"]["logistic_regression/s2"] == "stopped: code changed"
    assert log["status"]["lightgbm/s3"] == "pending"
    assert _recorded(journals / "logistic_regression__s2.jsonl") == [0]

    resumed = run_stage_b(
        project, config, shortlist, runner=runner, search_overrides=overrides, resume=True,
        code_check=Guard(),
    )  # fmt: skip
    for job, search in reference["searches"].items():
        again = resumed["searches"][job]["trials"]
        assert _without(again, *TIME_FIELDS) == _without(search["trials"], *TIME_FIELDS)
    assert resumed["finalists"] == reference["finalists"]


def test_stage_b_stops_at_a_failed_trial_and_continues_only_with_approval(setup_project) -> None:
    project = setup_project
    config = load_training_config(project)
    _pilot(project, {"logistic_regression": 0.1, "lightgbm": 0.2})
    shortlist = ["logistic_regression", "lightgbm"]
    overrides = {"max_trials": 3, "min_trials": 1}
    failing, calls = _stage_b_runner(fail_at_call=5)  # search 2 (logistic_regression/s2), trial 1
    with pytest.raises(TrialFailedError, match="trial 1 failed"):
        run_stage_b(project, config, shortlist, runner=failing, search_overrides=overrides)
    assert len(calls) == 5  # nothing ran after the failed trial
    journals = project.path(STAGE_B_JOURNALS)
    log = json.loads(project.path(RUNS_DIR / "stage_b.json").read_text("utf-8"))
    assert log["status"]["logistic_regression/s2"] == "stopped: trial failed"
    assert log["status"]["lightgbm/s1"] == "pending"
    s2 = journals / "logistic_regression__s2.jsonl"
    assert [e["record"]["state"] for e in _entries(s2) if e["kind"] == "trial"] == [
        "complete",
        "failed",
    ]
    files = {
        path: path.read_bytes()
        for path in (*journals.glob("*.jsonl"), project.path(RUNS_DIR / "stage_b.json"))
    }

    runner, more = _stage_b_runner()
    with pytest.raises(FailedTrialPendingError):  # a resume alone is not the approval
        run_stage_b(
            project, config, shortlist, runner=runner, search_overrides=overrides, resume=True
        )
    with pytest.raises(ValueError, match="only possible in a resume"):
        run_stage_b(
            project, config, shortlist, runner=runner, search_overrides=overrides,
            continue_after_failure=True,
        )  # fmt: skip
    assert more == [] and {path: path.read_bytes() for path in files} == files

    resumed = run_stage_b(
        project, config, shortlist, runner=runner, search_overrides=overrides, resume=True,
        continue_after_failure=True,
    )  # fmt: skip
    search = resumed["searches"]["logistic_regression/s2"]
    assert [t["state"] for t in search["trials"]] == ["complete", "failed", "complete", "complete"]
    assert search["completed"] == 3 and search["resumes"][0]["continue_after_failure"] == 1
    assert len(more) == 2 + 4 * 3  # the rest of search 2, then searches 3-6
    assert "continued with the owner's approval" in project.path(
        "reports/models/tuning.md"
    ).read_text("utf-8")
    with pytest.raises(JournalError, match="no search stopped at a failed trial"):
        run_stage_b(
            project, config, shortlist, runner=runner, search_overrides=overrides, resume=True,
            continue_after_failure=True,
        )  # fmt: skip


def test_stage_b_refuses_a_resume_without_journals(setup_project) -> None:
    project = setup_project
    config = load_training_config(project)
    _pilot(project, {"logistic_regression": 0.1, "lightgbm": 0.2})
    runner, calls = _stage_b_runner()
    with pytest.raises(NothingToResumeError):
        run_stage_b(
            project, config, ["logistic_regression", "lightgbm"], runner=runner, resume=True
        )
    for approval in ("rerun_memory_aborted", "continue_after_failure"):
        with pytest.raises(ValueError, match="only possible in a resume"):
            run_stage_b(
                project, config, ["logistic_regression", "lightgbm"], runner=runner,
                **{approval: True},
            )  # fmt: skip
    assert calls == []


def test_the_fingerprint_is_computed_from_the_project_by_default(setup_project) -> None:
    """Without an explicit environment, Stage B fingerprints the project it runs on."""
    project = setup_project
    environment = environment_fingerprint(project, shortlist=["a", "b"])
    assert environment["dataset"]["processed_sha256"] is not None
    assert set(environment["files_sha256"]) >= {"configs/training.yaml", "uv.lock", "dvc.yaml"}
    moved = dataclasses.replace(project)  # same project, same fingerprint
    assert environment_fingerprint(moved, shortlist=["a", "b"]) == environment
