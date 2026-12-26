"""Tests for scripts/check_repo_safety.py, including the legacy-artifact integrity check."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "check_repo_safety", ROOT / "scripts" / "check_repo_safety.py"
)
assert _spec is not None and _spec.loader is not None
safety = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(safety)


def test_original_research_artifacts_are_unchanged() -> None:
    assert safety.check_legacy(ROOT) == []


def test_data_files_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "sample.parquet").write_bytes(b"PAR1")
    problems = safety.check_file(Path("sample.parquet"), tmp_path)
    assert problems and "must not be committed" in problems[0]


def test_large_files_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_bytes(b"x" * (safety.MAX_BYTES + 1))
    assert any("exceeds" in problem for problem in safety.check_file(Path("big.txt"), tmp_path))


def test_private_keys_are_rejected(tmp_path: Path) -> None:
    header = "-----BEGIN " + "RSA PRIVATE KEY-----"  # split so this file is not flagged itself
    (tmp_path / "notes.md").write_text(f"{header}\nabc\n", encoding="utf-8")
    problems = safety.check_file(Path("notes.md"), tmp_path)
    assert any("private key" in problem for problem in problems)


def test_secret_file_names_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "kaggle.json").write_text("{}", encoding="utf-8")
    assert safety.check_file(Path("kaggle.json"), tmp_path)


def test_clean_source_file_passes(tmp_path: Path) -> None:
    (tmp_path / "module.py").write_text("print('hello')\n", encoding="utf-8")
    assert safety.check_file(Path("module.py"), tmp_path) == []


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
@pytest.mark.parametrize(
    "path",
    ["1_Data/raw/Base.csv", "1_Data/processed/base_validated.parquet", "artifacts/model.cbm"],
)
def test_gitignore_covers_data_and_artifacts(path: str) -> None:
    completed = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", path], cwd=ROOT, check=False
    )
    assert completed.returncode == 0, f"{path} is not ignored by .gitignore"
