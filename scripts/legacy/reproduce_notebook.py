"""Re-run the original notebook in the pinned legacy environment.

Run from the repository root with the legacy environment:

    uv run --project envs/legacy python scripts/legacy/reproduce_notebook.py

Steps: verify the original notebook's pinned SHA-256; copy it; replace the Kaggle data path with
the local ``1_Data/raw/Base.csv`` in the copy only (exactly one occurrence expected); execute the
copy with the ``fraudguard-legacy`` kernel; write the executed copy and run metadata to
``artifacts/legacy/`` (git-ignored); verify the original is still unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import nbformat
import yaml
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[2]
KERNEL_NAME = "fraudguard-legacy"
OUTPUT_DIR = ROOT / "artifacts" / "legacy"
REPRODUCED_NAME = "credit-fraud-analytics.reproduced.ipynb"
PACKAGES = (
    "numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "category-encoders",
    "lightgbm", "xgboost", "catboost", "matplotlib", "seaborn", "pyomo", "highspy",
)  # fmt: skip


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_versions() -> dict[str, str]:
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def check_kernel() -> None:
    """Make sure the kernel runs this environment's interpreter, not another Python."""
    spec = KernelSpecManager().get_kernel_spec(KERNEL_NAME)
    kernel_python = Path(spec.argv[0]).resolve()
    if kernel_python != Path(sys.executable).resolve():
        sys.exit(
            f"Kernel '{KERNEL_NAME}' runs {kernel_python}, not {sys.executable}. "
            "Re-install it with the command in envs/legacy/README.md."
        )


def patch_data_path(notebook: nbformat.NotebookNode, old: str, new: str) -> int:
    """Replace the path in the ``pd.read_csv(r"...")`` literal; return the patched cell index.

    The same path also appears in that cell's docstring; only the raw-string code literal
    ``r"<path>"`` is changed, so the copy differs from the original in exactly one place.
    """
    literal_old, literal_new = f'r"{old}"', f'r"{new}"'
    hits = [
        index
        for index, cell in enumerate(notebook.cells)
        if cell.cell_type == "code" and literal_old in cell.source
    ]
    if len(hits) != 1 or notebook.cells[hits[0]].source.count(literal_old) != 1:
        sys.exit(f"Expected exactly one occurrence of {literal_old!r}; found cells {hits}.")
    cell = notebook.cells[hits[0]]
    cell.source = cell.source.replace(literal_old, literal_new)
    return hits[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--timeout", type=int, default=7200, help="seconds allowed per cell")
    args = parser.parse_args()

    legacy = yaml.safe_load((ROOT / "configs" / "legacy.yaml").read_text("utf-8"))
    data_config = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text("utf-8"))
    notebook_rel = legacy["notebook"]["path"]
    original = ROOT / notebook_rel
    pinned = {item["path"]: item["sha256"] for item in legacy["artifacts"]}[notebook_rel]
    data_path = (ROOT / data_config["dataset"]["raw_path"]).resolve()

    if sha256(original) != pinned:
        sys.exit(f"{notebook_rel} does not match its pinned SHA-256; refusing to run.")
    if not data_path.is_file():
        sys.exit(f"Dataset not found at {data_path}; see 1_Data/README.md.")
    check_kernel()

    notebook = nbformat.read(original, as_version=4)
    patched_cell = patch_data_path(
        notebook, legacy["notebook"]["kaggle_data_path"], data_path.as_posix()
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    started = datetime.now(UTC)
    clock = time.perf_counter()
    client = NotebookClient(
        notebook,
        kernel_name=KERNEL_NAME,
        timeout=args.timeout,
        resources={"metadata": {"path": str(OUTPUT_DIR)}},
    )
    client.execute()
    elapsed = time.perf_counter() - clock
    nbformat.write(notebook, OUTPUT_DIR / REPRODUCED_NAME)

    unchanged = sha256(original) == pinned
    metadata = {
        "started_utc": started.isoformat(timespec="seconds"),
        "elapsed_seconds": round(elapsed, 1),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "patch": {
            "cell_index": patched_cell,
            "replaced": legacy["notebook"]["kaggle_data_path"],
            "with": data_config["dataset"]["raw_path"],
        },
        "original_sha256": pinned,
        "original_unchanged_after_run": unchanged,
        "data_sha256": sha256(data_path),
    }
    (OUTPUT_DIR / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Executed in {elapsed / 60:.1f} min; wrote {OUTPUT_DIR / REPRODUCED_NAME}")
    if not unchanged:
        print("ERROR: the original notebook changed during the run.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
