"""Command-line entry point: ``python -m fraudguard <group> <command>``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from fraudguard import __version__
from fraudguard.config import ConfigError, load_project
from fraudguard.data.ingest import ingest
from fraudguard.data.profile import write_profile
from fraudguard.data.schema import DataValidationError

EXIT_OK = 0
EXIT_VALIDATION_FAILED = 1
EXIT_MISSING_INPUT = 2
#: A stop-and-ask rule stopped the run (memory guard, a pre-registered gate such as the Stage B
#: time checkpoint or a changed shortlist, an exact tie): report and ask, never shrink or skip.
EXIT_STOPPED = 3


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fraudguard",
        description="FraudGuard command-line tools.",
    )
    parser.add_argument("--version", action="version", version=f"fraudguard {__version__}")
    groups = parser.add_subparsers(dest="group", required=True)
    data = groups.add_parser("data", help="data pipeline and data diagnostics")
    commands = data.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "validate", help="validate the raw CSV and write the validated Parquet copy"
    )
    commands.add_parser(
        "profile", help="write the aggregate profile of the development months (0-5)"
    )
    commands.add_parser(
        "checks",
        help="feature validity checks (labels of months 0-4; month-5 features without labels)",
    )
    commands.add_parser("shift", help="descriptive month-5 shift diagnostics (months 0-5)")
    commands.add_parser(
        "missing-codes",
        help="raw vs mapped missing-value codes on the development folds (months 0-4)",
    )
    commands.add_parser(
        "velocity-check",
        help="M2 addendum: with vs without the velocity features on the development folds",
    )
    features = groups.add_parser("features", help="feature and sampling commands (Phase 2)")
    feature_commands = features.add_subparsers(dest="command", required=True)
    feature_commands.add_parser(
        "stage-a-sample", help="draw and save the Stage A training samples (fit months only)"
    )
    models = groups.add_parser("models", help="model development commands (Phase 2)")
    model_commands = models.add_subparsers(dest="command", required=True)
    model_commands.add_parser(
        "pilot",
        help="measure training time and peak memory on development fold 2 (months 0-4 only)",
    )
    model_commands.add_parser(
        "stage-a", help="Stage A: the ten model types on each fold's Stage A sample (months 0-4)"
    )
    model_commands.add_parser(
        "stability", help="shortlist stability check on full fold-2 data (months 0-4)"
    )
    stage_b = model_commands.add_parser(
        "stage-b",
        help="Stage B: tune the shortlist x 3 strategies (months 0-4), after the checkpoint",
    )
    stage_b.add_argument(
        "--shortlist",
        metavar="TYPE,TYPE",
        type=lambda text: [name.strip() for name in text.split(",")],
        help="the owner's shortlist after the stability check changed the top two (decision of "
        "record); a shortlist the check confirmed cannot be replaced",
    )
    stage_b.add_argument(
        "--owner-approved",
        action="store_true",
        help="the owner approved a Stage B estimate above the time limit (decision of record)",
    )
    stage_b.add_argument(
        "--resume",
        action="store_true",
        help="continue the journals of an interrupted Stage B run after verifying them "
        "(protocol A1.12; same commit, configuration, data and libraries required)",
    )
    stage_b.add_argument(
        "--rerun-memory-aborted",
        action="store_true",
        help="with --resume: the owner approved running again, with the same settings, the "
        "trial a memory stop ended (decision of record)",
    )
    stage_b.add_argument(
        "--continue-after-failure",
        action="store_true",
        help="with --resume: the owner approved continuing a search past its failed trial; the "
        "failed trial stays recorded and uncounted, the sampler's next proposal runs "
        "(protocol A1.14, decision of record)",
    )
    model_commands.add_parser(
        "stage-c", help="Stage C: refit the finalists on months 0-4, score month 5, tie rule"
    )
    decision = groups.add_parser("decision", help="calibration, policy and frozen package (R2)")
    decision_commands = decision.add_subparsers(dest="command", required=True)
    decision_commands.add_parser(
        "fit", help="calibrate the champion on month 5, fit the policies, write the report"
    )
    decision_commands.add_parser(
        "freeze", help="hash the final package into the manifest (once; before any unlock)"
    )
    decision_commands.add_parser(
        "final",
        help="the single evaluation on months 6-7 (gate G3; needs the unlock variable, and "
        "refuses to run twice)",
    )
    return parser


def _run_validate() -> int:
    result = ingest(load_project())
    print(f"Validated {result.raw_path.name}: {result.n_rows:,} rows, {result.n_columns} columns")
    print(f"Fraud cases: {result.n_fraud:,}; SHA-256: {result.sha256}")
    for flag in result.validation.range_flags:
        print(
            f"Soft flag - {flag.column}: {flag.n_below:,} below and {flag.n_above:,} above the "
            f"documented range [{flag.documented_min:g}, {flag.documented_max:g}]"
        )
    print(f"Wrote {result.processed_path} and {result.summary_path}")
    return EXIT_OK


def _run_profile() -> int:
    markdown_path, json_path = write_profile(load_project())
    print(f"Wrote {markdown_path} and {json_path}")
    return EXIT_OK


def _run_monitored_report(
    target: Callable[[str], dict[str, Any]],
    render: Callable[[dict[str, Any]], str],
    json_path: Path,
    markdown_path: Path,
    label: str,
) -> int:
    """Run a heavy diagnostic in a monitored child process, then write its reports."""
    from fraudguard.reporting import write_report
    from fraudguard.resources import MemoryPolicy, gib, run_job
    from fraudguard.training_config import load_training_config

    project = load_project()
    policy = MemoryPolicy.from_config(load_training_config(project).resources)
    result = run_job(target, label=label, policy=policy, args=(str(project.root),))
    write_report(project, result.payload, json_path, markdown_path, render(result.payload))
    print(
        f"{label}: wrote {json_path.as_posix()} and {markdown_path.as_posix()} "
        f"({result.wall_seconds:.0f} s, peak {gib(result.peak_bytes)})"
    )
    return EXIT_OK


def _run_checks() -> int:
    from fraudguard.features import checks

    return _run_monitored_report(
        checks.compute_feature_checks,
        checks.render_feature_checks,
        checks.REPORT_JSON,
        checks.REPORT_MD,
        "feature checks",
    )


def _run_shift() -> int:
    from fraudguard.data import diagnostics

    return _run_monitored_report(
        diagnostics.compute_shift_report,
        diagnostics.render_shift_report,
        diagnostics.REPORT_JSON,
        diagnostics.REPORT_MD,
        "month-5 shift diagnostics",
    )


def _run_missing_codes() -> int:
    from fraudguard.features import missing_comparison

    return _run_monitored_report(
        missing_comparison.compute_missing_comparison,
        missing_comparison.render_missing_comparison,
        missing_comparison.REPORT_JSON,
        missing_comparison.REPORT_MD,
        "raw vs mapped missing codes",
    )


def _run_velocity_check() -> int:
    from fraudguard.features import velocity_check

    return _run_monitored_report(
        velocity_check.compute_velocity_check,
        velocity_check.render_velocity_check,
        velocity_check.REPORT_JSON,
        velocity_check.REPORT_MD,
        "velocity check",
    )


def _run_stage_a_sample() -> int:
    from fraudguard.features.sampling import MANIFEST_JSON, write_stage_a_samples
    from fraudguard.training_config import load_training_config

    project = load_project()
    manifest = write_stage_a_samples(project, load_training_config(project))
    for fold in manifest["folds"]:
        print(
            f"Fold {fold['fold']}: {fold['rows']:,} rows ({fold['fraud']:,} fraud) -> {fold['file']}"
        )
    print(f"Wrote {MANIFEST_JSON.as_posix()}")
    return EXIT_OK


def _training_runtime() -> tuple[Any, Any, Any, Any, str]:
    """Project, configuration, monitored runner, MLflow tracker and the verified commit for the
    training stages.

    Refuses to start unless the code and configuration are exactly the last commit.
    """
    from fraudguard.models.orchestration import monitored_runner
    from fraudguard.provenance import require_committed_code
    from fraudguard.resources import MemoryPolicy
    from fraudguard.tracking import Tracker
    from fraudguard.training_config import load_training_config

    project = load_project()
    commit = require_committed_code(project)
    print(f"Code: commit {commit[:12]} (no uncommitted code or configuration)")
    config = load_training_config(project)
    runner = monitored_runner(MemoryPolicy.from_config(config.resources))
    return project, config, runner, Tracker(project), commit


def _read_report(project: Any, name: str) -> dict[str, Any]:
    import json

    from fraudguard.models.orchestration import REPORTS

    path = project.path(REPORTS / name)
    if not path.is_file():
        raise FileNotFoundError(f"{(REPORTS / name).as_posix()} is missing: run the earlier stage")
    return json.loads(path.read_text("utf-8"))


def _run_stage_a(args: argparse.Namespace) -> int:
    from fraudguard.models.orchestration import run_stage_a

    project, config, runner, tracker, _ = _training_runtime()
    report = run_stage_a(project, config, runner=runner, tracker=tracker)
    print(f"Stage A shortlist: {', '.join(report['shortlist'])}")
    return EXIT_OK


def _run_stability(args: argparse.Namespace) -> int:
    from fraudguard.models.orchestration import run_stability_check

    project, config, runner, tracker, _ = _training_runtime()
    stage_a = _read_report(project, "stage_a.json")
    report = run_stability_check(project, config, stage_a, runner=runner, tracker=tracker)
    print(f"Shortlist confirmed: {', '.join(report['full_data_top'])}")
    return EXIT_OK


def _run_stage_b(args: argparse.Namespace) -> int:
    from fraudguard.models.orchestration import resolve_shortlist, run_stage_b
    from fraudguard.provenance import CodeGuard

    for flag, given in (
        ("--rerun-memory-aborted", args.rerun_memory_aborted),
        ("--continue-after-failure", args.continue_after_failure),
    ):
        if given and not args.resume:
            print(f"Error: {flag} is only valid with --resume", file=sys.stderr)
            return EXIT_MISSING_INPUT
    project, config, runner, tracker, commit = _training_runtime()
    shortlist, basis = resolve_shortlist(
        _read_report(project, "stability_check.json"),
        args.shortlist,
        config.stage_a.shortlist_size,
    )
    print(f"Stage B shortlist: {', '.join(shortlist)} ({basis})")
    report = run_stage_b(
        project,
        config,
        shortlist,
        runner=runner,
        tracker=tracker,
        owner_approved=args.owner_approved,
        shortlist_basis=basis,
        resume=args.resume,
        rerun_memory_aborted=args.rerun_memory_aborted,
        continue_after_failure=args.continue_after_failure,
        code_check=CodeGuard(project, commit),  # before and after every trial (A1.13)
    )
    resumed = " (continued from its journals)" if args.resume else ""
    print(f"Stage B finished{resumed}: {len(report['finalists'])} finalists")
    return EXIT_OK


def _run_stage_c(args: argparse.Namespace) -> int:
    from fraudguard.models.orchestration import run_stage_c

    project, config, runner, tracker, _ = _training_runtime()
    report = run_stage_c(
        project, config, _read_report(project, "tuning.json"), runner=runner, tracker=tracker
    )
    print(f"Champion: {report['champion']}")
    return EXIT_OK


def _run_decision_fit() -> int:
    from fraudguard.decision import stage
    from fraudguard.provenance import require_committed_code
    from fraudguard.reporting import write_report
    from fraudguard.resources import MemoryPolicy, gib, run_job
    from fraudguard.training_config import load_training_config

    project = load_project()
    commit = require_committed_code(project)
    print(f"Code: commit {commit[:12]} (no uncommitted code or configuration)")
    policy = MemoryPolicy.from_config(load_training_config(project).resources)
    result = run_job(
        stage.compute_decision, label="decision fit", policy=policy, args=(str(project.root),)
    )
    report = result.payload["report"]
    stage.write_package(project, result.payload["package"])
    write_report(project, report, stage.REPORT_JSON, stage.REPORT_MD, stage.render_decision(report))
    print(
        f"Wrote {stage.PACKAGE_DIR.as_posix()}/ and {stage.REPORT_MD.as_posix()} "
        f"({result.wall_seconds:.0f} s, peak {gib(result.peak_bytes)})"
    )
    return EXIT_OK


def _run_decision_freeze() -> int:
    from fraudguard.decision.package import MANIFEST_COPY, freeze_package
    from fraudguard.provenance import require_committed_code

    project = load_project()
    manifest = freeze_package(project, git_commit=require_committed_code(project))
    print(f"Froze {len(manifest['files'])} files; committed copy: {MANIFEST_COPY.as_posix()}")
    return EXIT_OK


def _run_decision_final() -> int:
    from fraudguard.evaluation import final
    from fraudguard.provenance import require_committed_code
    from fraudguard.reporting import write_report
    from fraudguard.resources import MemoryPolicy, gib, run_job
    from fraudguard.training_config import load_training_config

    project = load_project()
    commit = require_committed_code(project)
    print(f"Code: commit {commit[:12]} (no uncommitted code or configuration)")
    final.refuse_a_second_access(project)
    reason = (
        "Roadmap R3, gate G3 approved by the owner: the single final evaluation of the frozen "
        "champion and the notebook baseline"
    )
    policy = MemoryPolicy.from_config(load_training_config(project).resources)
    result = run_job(
        final.compute_final,
        label="final evaluation",
        policy=policy,
        args=(str(project.root), reason),
    )
    write_report(
        project,
        result.payload,
        final.REPORT_JSON,
        final.REPORT_MD,
        final.render_final(result.payload),
    )
    print(
        f"Wrote {final.REPORT_MD.as_posix()} "
        f"({result.wall_seconds:.0f} s, peak {gib(result.peak_bytes)})"
    )
    return EXIT_OK


def _run_pilot() -> int:
    from fraudguard.models.pilot import REPORT_DIR, run_pilot

    report = run_pilot(load_project())
    print(f"Pilot {report['status']}; reports written to {REPORT_DIR.as_posix()}/timing_pilot.*")
    if report["status"] != "complete":
        print(f"Stopped (stop and ask): {report['stop_reason']}", file=sys.stderr)
        return EXIT_STOPPED
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    from fraudguard.decision.stage import DecisionStageError
    from fraudguard.evaluation.final import FinalEvaluationError
    from fraudguard.evaluation.selection import UnresolvedTieError
    from fraudguard.freeze import FrozenManifestError
    from fraudguard.models.journal import JournalError
    from fraudguard.models.orchestration import StopAndAskError
    from fraudguard.models.tuning import TrialFailedError
    from fraudguard.provenance import CodeChangedError, UncommittedCodeError
    from fraudguard.resources import JobFailedError, MemoryBudgetError

    args = _build_parser().parse_args(argv)
    simple: dict[tuple[str, str], Callable[[], int]] = {
        ("data", "validate"): _run_validate,
        ("data", "profile"): _run_profile,
        ("data", "checks"): _run_checks,
        ("data", "shift"): _run_shift,
        ("data", "missing-codes"): _run_missing_codes,
        ("data", "velocity-check"): _run_velocity_check,
        ("features", "stage-a-sample"): _run_stage_a_sample,
        ("models", "pilot"): _run_pilot,
        ("decision", "fit"): _run_decision_fit,
        ("decision", "freeze"): _run_decision_freeze,
        ("decision", "final"): _run_decision_final,
    }
    with_args: dict[tuple[str, str], Callable[[argparse.Namespace], int]] = {
        ("models", "stage-a"): _run_stage_a,
        ("models", "stability"): _run_stability,
        ("models", "stage-b"): _run_stage_b,
        ("models", "stage-c"): _run_stage_c,
    }
    key = (args.group, args.command)
    try:
        return with_args[key](args) if key in with_args else simple[key]()
    except DataValidationError as exc:
        print(exc, file=sys.stderr)
        return EXIT_VALIDATION_FAILED
    except (FileNotFoundError, ConfigError, UncommittedCodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_MISSING_INPUT
    except (
        MemoryBudgetError,
        StopAndAskError,
        UnresolvedTieError,
        JournalError,
        CodeChangedError,
        TrialFailedError,
        DecisionStageError,
        FinalEvaluationError,
        FrozenManifestError,
    ) as exc:
        print(f"Stopped (stop and ask): {exc}", file=sys.stderr)
        return EXIT_STOPPED
    except JobFailedError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_VALIDATION_FAILED


if __name__ == "__main__":
    sys.exit(main())
