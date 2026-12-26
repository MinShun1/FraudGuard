"""The frozen-package manifest and its check at the test unlock (protocol A1.8 and A2.5).

When the champion, the notebook baseline, the calibrator and the decision policy are final
(roadmap R2), every file of the package and its provenance is hashed into the manifest at
``artifacts/frozen/manifest.json``. Unlocking months 6-7 re-hashes every listed file and refuses
on any missing or changed file, so nothing can change between the freeze and the evaluation
without blocking the unlock. Like the rest of the test lock, this is a procedural safeguard,
not a security boundary (protocol section 3.2).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fraudguard.config import Project

MANIFEST_FORMAT = 1
#: Files every frozen package must contain (protocol A2.5). A pipeline file holds the
#: preprocessing and the model together; CatBoost keeps its model in a file of its own.
REQUIRED_ROLES: tuple[str, ...] = (
    "champion_pipeline",
    "champion_metadata",
    "calibrator",
    "policy",
    "scenario_table",
    "baseline_pipeline",
    "baseline_model",
    "baseline_metadata",
)
#: Provenance hashed with every package: configuration, sampling manifest, dependencies, and
#: the code that decides a score, an action or a reported metric.
PROVENANCE_FILES: dict[str, str] = {
    "config_data": "configs/data.yaml",
    "config_features": "configs/features.yaml",
    "config_training": "configs/training.yaml",
    "config_policy": "configs/policy.yaml",
    "stage_a_sampling_manifest": "reports/models/stage_a_sampling.json",
    "uv_lock": "uv.lock",
    "pyproject": "pyproject.toml",
    "code_lean_dtypes": "src/fraudguard/data/lean.py",
    "code_missing_codes": "src/fraudguard/data/missing.py",
    "code_preprocessing": "src/fraudguard/features/pipeline.py",
    "code_model_types": "src/fraudguard/models/families.py",
    "code_pipeline": "src/fraudguard/models/strategies.py",
    "code_calibrator": "src/fraudguard/decision/calibrator.py",
    "code_policy": "src/fraudguard/decision/policy.py",
    "code_metrics": "src/fraudguard/evaluation/metrics.py",
    "code_calibration_metrics": "src/fraudguard/evaluation/calibration.py",
    "code_bootstrap": "src/fraudguard/evaluation/bootstrap.py",
}


class FrozenManifestError(RuntimeError):
    """The manifest is missing, incomplete, or a listed file is missing or changed."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(project: Project, path: Path | str) -> str:
    resolved = project.path(path).resolve()
    try:
        return resolved.relative_to(project.root.resolve()).as_posix()
    except ValueError as exc:
        raise FrozenManifestError(
            f"{path} lies outside the project; frozen files must not"
        ) from exc


def build_manifest(
    project: Project,
    package: Mapping[str, Path | str],
    *,
    git_commit: str | None,
    notes: str = "",
) -> dict[str, Any]:
    """Hash the package files and the provenance files into a manifest (not yet written)."""
    missing = [role for role in REQUIRED_ROLES if role not in package]
    if missing:
        raise FrozenManifestError(f"the frozen package lacks {missing}")
    clashes = sorted(set(package) & set(PROVENANCE_FILES))
    if clashes:
        raise FrozenManifestError(f"package roles clash with provenance roles: {clashes}")
    entries = []
    for role, path in [*sorted(package.items()), *PROVENANCE_FILES.items()]:
        resolved = project.path(path)
        if not resolved.is_file():
            raise FrozenManifestError(f"{role}: {path} does not exist")
        entries.append(
            {
                "role": role,
                "path": _relative(project, path),
                "sha256": sha256_of(resolved),
                "bytes": resolved.stat().st_size,
            }
        )
    return {
        "format": MANIFEST_FORMAT,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "dataset_sha256_pinned": project.data.dataset.sha256,
        "notes": notes,
        "files": entries,
    }


def write_manifest(project: Project, manifest: dict[str, Any], *, replace: bool = False) -> Path:
    """Write the manifest. An existing one is kept unless ``replace`` (a documented re-freeze)."""
    path = project.path(project.data.test_lock.manifest_path)
    if path.exists() and not replace:
        raise FrozenManifestError(
            "a frozen manifest already exists; re-freezing needs a documented protocol amendment"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return path


def verify_manifest(project: Project) -> dict[str, Any]:
    """Re-hash every file in the manifest; raise if anything is missing or has changed."""
    path = project.path(project.data.test_lock.manifest_path)
    if not path.is_file():
        raise FrozenManifestError(f"no frozen manifest at {project.data.test_lock.manifest_path}")
    try:
        manifest = json.loads(path.read_text("utf-8"))
        entries = manifest["files"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise FrozenManifestError("the frozen manifest is not readable") from exc
    roles = {entry.get("role") for entry in entries}
    missing = [role for role in (*REQUIRED_ROLES, *PROVENANCE_FILES) if role not in roles]
    if missing:
        raise FrozenManifestError(f"the frozen manifest lacks {missing}")
    for entry in entries:
        file = project.path(entry["path"])
        if not file.is_file():
            raise FrozenManifestError(f"{entry['role']}: {entry['path']} is missing")
        if sha256_of(file) != entry["sha256"]:
            raise FrozenManifestError(
                f"{entry['role']}: {entry['path']} changed after the freeze (SHA-256 mismatch)"
            )
    return manifest
