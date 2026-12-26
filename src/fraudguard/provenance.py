"""Provenance recorded with every tracked run and saved model (Phase 2 plan, section 5).

Code (git commit and whether the tree had uncommitted changes), data (the pinned SHA-256 of
``Base.csv``), configuration and lockfile hashes, and library versions.

The training guard (owner's decision before M5): a training command refuses to start while
any file that decides what training does (:data:`CODE_PATHS`) differs from the last commit,
staged, unstaged or untracked, so every result can be traced to exactly one commit. Stage
outputs (reports, ``dvc.lock``, artifacts) are not code and never block the next stage.
During Stage B the same check runs again before and after every trial (:class:`CodeGuard`,
protocol A1.13), so a search never mixes trials from two versions of the code.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from fraudguard.config import Project

LIBRARIES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "scikit-learn",
    "catboost",
    "lightgbm",
    "xgboost",
    "imbalanced-learn",
    "category-encoders",
    "optuna",
    "mlflow",
)
HASHED_FILES: dict[str, str] = {
    "training_config_sha256": "configs/training.yaml",
    "policy_config_sha256": "configs/policy.yaml",
    "uv_lock_sha256": "uv.lock",
    "stage_a_sampling_sha256": "reports/models/stage_a_sampling.json",
}
#: Paths that decide what a training run does: the package, the configurations, the
#: dependency pins and the pipeline commands.
CODE_PATHS: tuple[str, ...] = ("src", "configs", "pyproject.toml", "uv.lock", "dvc.yaml")


class UncommittedCodeError(RuntimeError):
    """Training refused: code or configuration differs from the last commit, or cannot be
    checked."""


class CodeChangedError(RuntimeError):
    """A training run stopped: its code or configuration changed while it was running."""


def sha256_file(path: Path) -> str | None:
    """SHA-256 of a file, or None if it does not exist."""
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(root: Path, *args: str, strip: bool = True) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() if strip else completed.stdout


def uncommitted_code(project: Project) -> list[str] | None:
    """Paths under :data:`CODE_PATHS` that differ from the last commit (staged, unstaged or
    untracked), or None when the project root is not the top of a git repository."""
    top = _git(project.root, "rev-parse", "--show-toplevel")
    if top is None or Path(top).resolve() != project.root.resolve():
        return None
    status = _git(
        project.root,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "--",
        *CODE_PATHS,
        strip=False,
    )
    if status is None:
        return None
    return [line[3:] for line in status.splitlines() if line.strip()]


def require_committed_code(project: Project) -> str:
    """The commit a training run uses; raises when the code is not exactly that commit."""
    changed = uncommitted_code(project)
    if changed is None:
        raise UncommittedCodeError(
            f"cannot verify that the code is committed: {project.root} is not the top of a git "
            "repository"
        )
    if changed:
        listed = ", ".join(changed[:10]) + (
            f" and {len(changed) - 10} more" if len(changed) > 10 else ""
        )
        raise UncommittedCodeError(
            f"training refused: commit or revert these changes first: {listed}"
        )
    commit = _git(project.root, "rev-parse", "HEAD")
    if not commit:
        raise UncommittedCodeError("cannot verify that the code is committed: no commit found")
    return commit


def head_commit(root: Path) -> str | None:
    """The commit checked out at ``root``, or None outside a git repository."""
    return _git(root, "rev-parse", "HEAD") or None


def code_change(project: Project, commit: str) -> str | None:
    """How the code and configuration now differ from ``commit``, or None if they do not.

    A moved HEAD counts (even a commit that changes only documentation), and so does any
    staged, unstaged or untracked change under :data:`CODE_PATHS`. Stage outputs do not.
    """
    head = head_commit(project.root)
    if head != commit:
        return f"HEAD moved from {commit[:12]} to {head[:12] if head else 'no commit'}"
    changed = uncommitted_code(project)
    if changed is None:
        return f"{project.root} can no longer be checked as the top of a git repository"
    if changed:
        listed = ", ".join(changed[:10]) + (
            f" and {len(changed) - 10} more" if len(changed) > 10 else ""
        )
        return f"uncommitted changes in {listed}"
    return None


@dataclass(frozen=True)
class CodeGuard:
    """The code check before and after every Stage B trial (protocol A1.13).

    Calling it raises :class:`CodeChangedError` when the code or configuration differs from
    the commit the run started from.
    """

    project: Project
    commit: str

    def __call__(self) -> None:
        change = code_change(self.project, self.commit)
        if change is not None:
            raise CodeChangedError(
                f"the code changed while the run was in progress ({change}). The search "
                "stopped; its finished trials are kept, and the trial that was running is not "
                "recorded. Continue only from the original commit (--resume), or start over."
            )


def library_versions() -> dict[str, str]:
    versions = {}
    for name in LIBRARIES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def provenance(project: Project) -> dict[str, Any]:
    """Everything needed to tell which code, data and configuration produced a result."""
    status = _git(project.root, "status", "--porcelain")
    record: dict[str, Any] = {
        "git_commit": _git(project.root, "rev-parse", "HEAD"),
        "uncommitted_changes": bool(status),  # anywhere in the tree, stage outputs included
        "uncommitted_code": uncommitted_code(project),  # what the training guard checks
        "dataset_sha256": project.data.dataset.sha256,
        "python": platform.python_version(),
        "libraries": library_versions(),
    }
    for key, relative in HASHED_FILES.items():
        record[key] = sha256_file(project.path(relative))
    return record
