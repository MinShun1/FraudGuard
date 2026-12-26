"""Writing generated reports: a JSON file for machines and a Markdown file for people."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fraudguard.config import Project


def write_report(
    project: Project, report: dict[str, Any], json_path: Path, markdown_path: Path, markdown: str
) -> tuple[Path, Path]:
    """Write both files with LF line endings (stable hashes on every platform)."""
    json_target = project.path(json_path)
    markdown_target = project.path(markdown_path)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    markdown_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    markdown_target.write_text(markdown, encoding="utf-8", newline="\n")
    return json_target, markdown_target
