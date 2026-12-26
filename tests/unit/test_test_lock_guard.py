"""Test-lock guard (protocol section 3; plan section 2.7, layer 4).

Two static checks over the source code:

1. Only the data layer reads data files. Every other module goes through
   ``load_development_frame`` (which cannot return months 6-7) or ``load_test_frame``.
2. Only the final-evaluation module (milestone M7) may reach the test months: no other module
   refers to ``load_test_frame`` or ``unlock_test``.

Like the lock itself, this is a procedural safeguard: it catches accidental use in this
repository's code, not a deliberate bypass.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.conftest import ROOT

SCANNED = (ROOT / "src" / "fraudguard", ROOT / "scripts")
DATA_READERS = frozenset(
    {"read_parquet", "read_table", "read_csv", "ParquetFile", "ParquetDataset", "read_feather"}
)
READER_ALLOWLIST = frozenset({"src/fraudguard/data/ingest.py", "src/fraudguard/data/splits.py"})
TEST_MONTH_ENTRIES = frozenset({"load_test_frame", "unlock_test"})
UNLOCK_ALLOWLIST = frozenset(
    {"src/fraudguard/data/splits.py", "src/fraudguard/evaluation/final.py"}
)


def _modules() -> list[tuple[str, ast.Module]]:
    modules = []
    for base in SCANNED:
        for path in sorted(base.rglob("*.py")):
            name = path.relative_to(ROOT).as_posix()
            modules.append((name, ast.parse(path.read_text("utf-8"), filename=name)))
    return modules


def _called_name(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    return None


def data_reads(tree: ast.Module) -> list[tuple[int, str]]:
    return [
        (node.lineno, name)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and (name := _called_name(node)) in DATA_READERS
    ]


def references_to_test_months(tree: ast.Module) -> list[tuple[int, str]]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in TEST_MONTH_ENTRIES:
            found.append((node.lineno, node.id))
        elif isinstance(node, ast.Attribute) and node.attr in TEST_MONTH_ENTRIES:
            found.append((node.lineno, node.attr))
        elif isinstance(node, ast.ImportFrom):
            found += [(node.lineno, a.name) for a in node.names if a.name in TEST_MONTH_ENTRIES]
    return found


def test_only_the_data_layer_reads_data_files() -> None:
    offenders = [
        f"{name}:{line} calls {call}"
        for name, tree in _modules()
        if name not in READER_ALLOWLIST
        for line, call in data_reads(tree)
    ]
    assert offenders == []


def test_only_the_final_evaluation_may_reach_the_test_months() -> None:
    offenders = [
        f"{name}:{line} refers to {entry}"
        for name, tree in _modules()
        if name not in UNLOCK_ALLOWLIST
        for line, entry in references_to_test_months(tree)
    ]
    assert offenders == []


def test_the_guard_catches_violations() -> None:
    sneaky = ast.parse(
        "import pandas as pd\n"
        "from fraudguard.data.splits import load_test_frame\n"
        "frame = pd.read_parquet('1_Data/processed/base_validated.parquet')\n"
        "test = load_test_frame(project, reason='peek')\n"
    )
    assert [call for _, call in data_reads(sneaky)] == ["read_parquet"]
    assert {entry for _, entry in references_to_test_months(sneaky)} == {"load_test_frame"}


def test_scanned_folders_exist() -> None:
    assert all(Path(base).is_dir() for base in SCANNED)
