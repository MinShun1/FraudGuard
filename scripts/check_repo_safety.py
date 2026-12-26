"""Guard against committing data, model files or secrets, and against legacy-file changes.

Usage:
    python scripts/check_repo_safety.py --all          # every file tracked by git (CI)
    python scripts/check_repo_safety.py FILE [FILE...]  # given files (pre-commit hook)

The legacy research artifacts listed in configs/legacy.yaml are always verified against
their pinned SHA-256 hashes. Exit code 0 when clean, 1 when a problem is found.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LEGACY_CONFIG = ROOT / "configs" / "legacy.yaml"
MAX_BYTES = 1_048_576  # 1 MiB

# Data and model formats that must never be committed (dataset licence, repository hygiene).
FORBIDDEN_SUFFIXES = frozenset(
    {
        ".csv", ".tsv", ".parquet", ".feather", ".arrow", ".xlsx", ".xls",
        ".pkl", ".pickle", ".joblib", ".cbm", ".onnx", ".h5", ".hdf5", ".npy", ".npz",
        ".zip", ".gz", ".7z", ".rar", ".tar",
        ".db", ".sqlite", ".sqlite3",
    }
)  # fmt: skip
FORBIDDEN_NAMES = frozenset({".env", "kaggle.json", "id_rsa", "id_ed25519", "credentials.json"})
# Files allowed to exceed MAX_BYTES (lockfiles grow with the dependency tree).
LARGE_FILE_ALLOWLIST = frozenset({"uv.lock", "envs/legacy/uv.lock"})

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[bytes]], ...] = (
    ("private key", re.compile(rb"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----")),
    ("AWS access key id", re.compile(rb"\bAKIA[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(rb"\b(?:ghp|gho|ghs|ghu)_[A-Za-z0-9]{36}\b")),
    ("GitHub fine-grained token", re.compile(rb"\bgithub_pat_[A-Za-z0-9_]{50,}\b")),
    ("Kaggle API key", re.compile(rb'"key"\s*:\s*"[0-9a-f]{32}"')),
)


def tracked_files(root: Path = ROOT) -> list[Path]:
    """Files tracked by git, relative to the repository root."""
    output = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True
    ).stdout
    return [Path(name) for name in output.decode("utf-8").split("\0") if name]


def check_file(relative: Path, root: Path = ROOT) -> list[str]:
    """Problems found in one file (path relative to ``root``)."""
    path = root / relative
    if not path.is_file():
        return []  # deleted or renamed in this change
    posix = relative.as_posix()
    problems: list[str] = []
    if path.suffix.lower() in FORBIDDEN_SUFFIXES:
        problems.append(f"{posix}: data or model file type '{path.suffix}' must not be committed")
    if path.name.lower() in FORBIDDEN_NAMES:
        problems.append(f"{posix}: file name suggests secrets or credentials")
    size = path.stat().st_size
    if size > MAX_BYTES and posix not in LARGE_FILE_ALLOWLIST:
        problems.append(f"{posix}: {size:,} bytes exceeds the {MAX_BYTES:,}-byte limit")
    content = path.read_bytes()
    for label, pattern in SECRET_PATTERNS:
        if pattern.search(content):
            problems.append(f"{posix}: looks like it contains a {label}")
    return problems


def check_legacy(root: Path = ROOT, config: Path | None = None) -> list[str]:
    """Verify the pinned SHA-256 of every legacy research artifact."""
    settings = yaml.safe_load((config or root / "configs" / "legacy.yaml").read_text("utf-8"))
    problems: list[str] = []
    for artifact in settings["artifacts"]:
        path = root / artifact["path"]
        if not path.is_file():
            problems.append(f"{artifact['path']}: legacy artifact is missing")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != artifact["sha256"]:
            problems.append(f"{artifact['path']}: legacy artifact changed (sha256 {digest})")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", help="files to check (default: none)")
    parser.add_argument("--all", action="store_true", help="check every tracked file")
    args = parser.parse_args(argv)

    if args.all:
        files = tracked_files()
    else:
        files = []
        for name in args.files:
            candidate = Path(name).resolve()
            try:
                files.append(candidate.relative_to(ROOT))
            except ValueError:
                files.append(Path(name))
    problems = [problem for relative in files for problem in check_file(relative)]
    problems.extend(check_legacy())

    if problems:
        print("Repository safety check failed:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print(f"Repository safety check passed ({len(files)} file(s), legacy artifacts unchanged).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
