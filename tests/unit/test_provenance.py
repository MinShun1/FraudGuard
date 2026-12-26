"""The training guard: no training run starts from code that differs from the last commit."""

from __future__ import annotations

import dataclasses
import re
import subprocess
from pathlib import Path

import pytest

from fraudguard.config import Project
from fraudguard.provenance import (
    CODE_PATHS,
    CodeChangedError,
    CodeGuard,
    UncommittedCodeError,
    code_change,
    provenance,
    require_committed_code,
)

COMMITTED = ("src/fraudguard/module.py", "configs/training.yaml", "pyproject.toml", "uv.lock")


def _git(root: Path, *args: str) -> str:
    completed = subprocess.run(
        [
            "git",
            "-c",
            "user.name=FraudGuard tests",
            "-c",
            "user.email=tests@example.invalid",
            *args,
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout


@pytest.fixture
def repo(tmp_path: Path, project: Project) -> Project:
    """A git repository holding a minimal project, everything committed."""
    root = tmp_path / "repo"
    for relative in (*COMMITTED, "dvc.yaml", "reports/models/stage_a.json"):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x = 1\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "initial")
    return dataclasses.replace(project, root=root)


def test_a_clean_tree_passes_and_names_its_commit(repo: Project) -> None:
    assert require_committed_code(repo) == _git(repo.root, "rev-parse", "HEAD").strip()
    assert provenance(repo)["uncommitted_code"] == []


@pytest.mark.parametrize("relative", [*COMMITTED, "dvc.yaml"])
def test_a_changed_code_or_config_file_is_refused(repo: Project, relative: str) -> None:
    (repo.root / relative).write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(UncommittedCodeError, match=re.escape(relative)):
        require_committed_code(repo)


def test_staged_and_untracked_code_is_refused(repo: Project) -> None:
    (repo.root / "configs" / "training.yaml").write_text("x = 3\n", encoding="utf-8")
    _git(repo.root, "add", "configs/training.yaml")
    with pytest.raises(UncommittedCodeError, match=re.escape("configs/training.yaml")):
        require_committed_code(repo)
    _git(repo.root, "commit", "-q", "-m", "commit the config")
    (repo.root / "src" / "fraudguard" / "new_module.py").write_text("y = 1\n", encoding="utf-8")
    with pytest.raises(UncommittedCodeError, match=re.escape("new_module.py")):
        require_committed_code(repo)
    assert provenance(repo)["uncommitted_code"] == ["src/fraudguard/new_module.py"]


def test_stage_outputs_do_not_block_the_next_stage(repo: Project) -> None:
    (repo.root / "reports" / "models" / "stage_a.json").write_text("{}\n", encoding="utf-8")
    (repo.root / "reports" / "models" / "stability_check.json").write_text("{}\n", encoding="utf-8")
    (repo.root / "dvc.lock").write_text("schema: '2.0'\n", encoding="utf-8")
    require_committed_code(repo)
    assert provenance(repo)["uncommitted_changes"] is True  # the whole tree still shows them


def test_without_a_repository_at_the_project_root_nothing_can_be_verified(
    repo: Project, tmp_path: Path
) -> None:
    outside = tmp_path / "not_a_repo"
    outside.mkdir()
    with pytest.raises(UncommittedCodeError, match="cannot verify"):
        require_committed_code(dataclasses.replace(repo, root=outside))
    # A project nested inside another repository is not that repository's root either.
    nested = repo.root / "src"
    with pytest.raises(UncommittedCodeError, match="cannot verify"):
        require_committed_code(dataclasses.replace(repo, root=nested))


def test_the_guarded_paths_cover_code_configuration_and_the_pipeline() -> None:
    assert set(CODE_PATHS) == {"src", "configs", "pyproject.toml", "uv.lock", "dvc.yaml"}


# ------------------------------------------- the code check during Stage B (protocol A1.13)


def test_the_code_check_passes_while_only_stage_outputs_change(repo: Project) -> None:
    commit = require_committed_code(repo)
    assert code_change(repo, commit) is None
    (repo.root / "reports" / "models" / "stage_a.json").write_text("{}\n", encoding="utf-8")
    (repo.root / "reports" / "models" / "tuning.json").write_text("{}\n", encoding="utf-8")
    (repo.root / "dvc.lock").write_text("schema: '2.0'\n", encoding="utf-8")
    assert code_change(repo, commit) is None
    CodeGuard(repo, commit)()  # raises nothing


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("edited code", "uncommitted changes in src/fraudguard/module.py"),
        ("new code file", "uncommitted changes in src/fraudguard/extra.py"),
        ("edited configuration", "uncommitted changes in configs/training.yaml"),
        ("staged change", "uncommitted changes in uv.lock"),
        ("edited pipeline", "uncommitted changes in dvc.yaml"),
        ("documentation-only commit", "HEAD moved from"),
    ],
)
def test_the_code_check_stops_on_any_change_to_the_code(
    repo: Project, change: str, message: str
) -> None:
    commit = require_committed_code(repo)
    root = repo.root
    if change == "edited code":
        (root / "src" / "fraudguard" / "module.py").write_text("x = 2\n", encoding="utf-8")
    elif change == "new code file":
        (root / "src" / "fraudguard" / "extra.py").write_text("y = 1\n", encoding="utf-8")
    elif change == "edited configuration":
        (root / "configs" / "training.yaml").write_text("x: 2\n", encoding="utf-8")
    elif change == "staged change":
        (root / "uv.lock").write_text("other pins\n", encoding="utf-8")
        _git(root, "add", "uv.lock")
    elif change == "edited pipeline":
        (root / "dvc.yaml").write_text("stages: {}\n", encoding="utf-8")
    elif change == "documentation-only commit":
        (root / "notes.md").write_text("a note\n", encoding="utf-8")
        _git(root, "add", "notes.md")
        _git(root, "commit", "-q", "-m", "a note")
    assert message in (code_change(repo, commit) or "")
    with pytest.raises(CodeChangedError, match=re.escape(message)):
        CodeGuard(repo, commit)()


def test_the_code_check_stops_when_the_repository_cannot_be_checked(
    repo: Project, tmp_path: Path
) -> None:
    commit = require_committed_code(repo)
    outside = tmp_path / "not_a_repo"
    outside.mkdir()
    with pytest.raises(CodeChangedError):
        CodeGuard(dataclasses.replace(repo, root=outside), commit)()
