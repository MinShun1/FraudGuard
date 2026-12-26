"""The frozen-package manifest: complete, hash-checked, never silently overwritten."""

from __future__ import annotations

from pathlib import Path

import pytest

from fraudguard.config import Project
from fraudguard.freeze import (
    PROVENANCE_FILES,
    REQUIRED_ROLES,
    FrozenManifestError,
    build_manifest,
    sha256_of,
    verify_manifest,
    write_manifest,
)


def test_manifest_lists_every_file_with_its_hash(data_project: Project, frozen_package) -> None:
    manifest = build_manifest(data_project, frozen_package, git_commit="abc1234")
    roles = [entry["role"] for entry in manifest["files"]]
    assert set(roles) == set(REQUIRED_ROLES) | set(PROVENANCE_FILES)
    for entry in manifest["files"]:
        assert entry["sha256"] == sha256_of(data_project.path(entry["path"]))
        assert not Path(entry["path"]).is_absolute()
    assert manifest["dataset_sha256_pinned"] == data_project.data.dataset.sha256
    write_manifest(data_project, manifest)
    assert verify_manifest(data_project)["files"] == manifest["files"]


def test_a_changed_or_missing_file_fails_the_check(data_project: Project, frozen_package) -> None:
    write_manifest(data_project, build_manifest(data_project, frozen_package, git_commit=None))
    frozen_package["champion_pipeline"].write_bytes(b"retrained after the freeze")
    with pytest.raises(FrozenManifestError, match="changed after the freeze"):
        verify_manifest(data_project)
    frozen_package["champion_pipeline"].unlink()
    with pytest.raises(FrozenManifestError, match="missing"):
        verify_manifest(data_project)


def test_a_changed_config_fails_the_check(data_project: Project, frozen_package) -> None:
    write_manifest(data_project, build_manifest(data_project, frozen_package, git_commit=None))
    policy = data_project.path("configs/policy.yaml")
    policy.write_text(policy.read_text("utf-8") + "\n# edited\n", encoding="utf-8")
    with pytest.raises(FrozenManifestError, match="config_policy"):
        verify_manifest(data_project)


def test_an_incomplete_package_is_refused(data_project: Project, frozen_package) -> None:
    del frozen_package["calibrator"]
    with pytest.raises(FrozenManifestError, match="calibrator"):
        build_manifest(data_project, frozen_package, git_commit=None)


def test_an_existing_manifest_is_never_silently_replaced(
    data_project: Project, frozen_package
) -> None:
    manifest = build_manifest(data_project, frozen_package, git_commit=None)
    write_manifest(data_project, manifest)
    with pytest.raises(FrozenManifestError, match="already exists"):
        write_manifest(data_project, manifest)
    write_manifest(data_project, manifest, replace=True)


def test_files_outside_the_project_are_refused(
    data_project: Project, frozen_package, tmp_path_factory
) -> None:
    outside = tmp_path_factory.mktemp("elsewhere") / "model.bin"
    outside.write_bytes(b"model")
    frozen_package["champion_pipeline"] = outside
    with pytest.raises(FrozenManifestError, match="outside the project"):
        build_manifest(data_project, frozen_package, git_commit=None)


def test_no_manifest_fails_the_check(data_project: Project) -> None:
    with pytest.raises(FrozenManifestError, match="no frozen manifest"):
        verify_manifest(data_project)
