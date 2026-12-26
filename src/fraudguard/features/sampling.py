"""Training-row sampling: the Stage A sample and the undersampling of S1, S3 and the legacy recipe.

Rows are identified by :func:`fraudguard.data.splits.development_row_ids`: a row's position in
the validated file, which is ordered by month. Sampling therefore never depends on how a frame
was loaded or filtered.

Stage A sample (protocol amendment A1.1): for each development fold, all fraud rows of its fit
months plus 25% of each fit month's legitimate rows, drawn without replacement with a fixed seed.
Each month's draw depends only on (seed, month), so a month contributes the same rows to every
fold that fits on it and the fold samples are nested. Evaluation months are never sampled.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fraudguard.config import Project
from fraudguard.data.splits import development_row_ids, load_development_frame
from fraudguard.training_config import TrainingConfig

SAMPLE_DIR = Path("artifacts/samples")
MANIFEST_JSON = Path("reports/models/stage_a_sampling.json")
MANIFEST_MD = Path("reports/models/stage_a_sampling.md")
ROW_ID_DEFINITION = (
    "position among the development months' rows in the validated file; the file is ordered "
    "by month, so this is also the row's 0-based data-row number in Base.csv"
)


class SampleIntegrityError(RuntimeError):
    """A saved sample does not match its manifest."""


def legitimate_draw(
    legitimate_ids: np.ndarray, *, fraction: float, seed: int, month: int
) -> np.ndarray:
    """One month's legitimate draw: ``round(fraction x count)`` rows, without replacement."""
    population = np.sort(legitimate_ids)
    size = round(fraction * len(population))
    rng = np.random.default_rng([seed, month])
    return np.sort(rng.choice(population, size=size, replace=False))


def stage_a_sample(
    row_ids: np.ndarray,
    labels: np.ndarray,
    months: np.ndarray,
    *,
    fit_months: tuple[int, ...],
    fraction: float,
    seed: int,
) -> np.ndarray:
    """Sorted identifiers of one fold's Stage A sample (all fraud + each month's draw)."""
    parts = []
    for month in sorted(fit_months):
        in_month = months == month
        if not in_month.any():
            raise ValueError(f"no rows for fit month {month}")
        parts.append(row_ids[in_month & (labels == 1)])
        parts.append(
            legitimate_draw(
                row_ids[in_month & (labels == 0)], fraction=fraction, seed=seed, month=month
            )
        )
    return np.sort(np.concatenate(parts))


def undersample(
    row_ids: np.ndarray, labels: np.ndarray, *, legitimate_per_fraud: int, seed: int
) -> np.ndarray:
    """All fraud rows plus ``legitimate_per_fraud`` legitimate rows per fraud row (no new rows)."""
    fraud = np.sort(row_ids[labels == 1])
    legitimate = np.sort(row_ids[labels == 0])
    size = legitimate_per_fraud * len(fraud)
    if size > len(legitimate):
        raise ValueError(f"needs {size} legitimate rows but only {len(legitimate)} are available")
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([fraud, rng.choice(legitimate, size=size, replace=False)]))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class MonthLabels:
    row_ids: np.ndarray
    labels: np.ndarray
    months: np.ndarray


def fit_month_labels(project: Project, months: tuple[int, ...]) -> MonthLabels:
    """Row identifiers, labels and months of ``months``, reading only those two columns."""
    time_column, target = project.features.time.name, project.features.target.name
    frame = load_development_frame(project, months=months, columns=[target])
    month_values = frame[time_column].to_numpy()
    row_ids = development_row_ids(project, months=months)
    if len(row_ids) != len(month_values):
        raise ValueError("row identifiers do not line up with the rows read")
    return MonthLabels(
        row_ids=row_ids,
        labels=frame[target].to_numpy().astype(np.int8),
        months=month_values,
    )


def build_stage_a_samples(project: Project, config: TrainingConfig) -> dict[str, Any]:
    """Draw every fold's Stage A sample, save the identifiers and return the manifest."""
    folds = project.data.development_folds
    fit_months = tuple(sorted({m for fold in folds for m in fold.fit_months}))
    data = fit_month_labels(project, fit_months)
    sample = config.stage_a.sample
    directory = project.path(SAMPLE_DIR)
    directory.mkdir(parents=True, exist_ok=True)

    months_summary: dict[str, dict[str, int]] = {}
    for month in fit_months:
        in_month = data.months == month
        legitimate = int((in_month & (data.labels == 0)).sum())
        months_summary[str(month)] = {
            "rows": int(in_month.sum()),
            "fraud": int((in_month & (data.labels == 1)).sum()),
            "legitimate": legitimate,
            "legitimate_sampled": round(sample.legitimate_fraction * legitimate),
        }
    fold_entries = []
    for number, fold in enumerate(folds, start=1):
        ids = stage_a_sample(
            data.row_ids,
            data.labels,
            data.months,
            fit_months=fold.fit_months,
            fraction=sample.legitimate_fraction,
            seed=sample.seed,
        )
        path = directory / f"stage_a_fold{number}.npy"
        np.save(path, ids.astype(np.int64), allow_pickle=False)
        chosen = np.isin(data.row_ids, ids)
        fold_entries.append(
            {
                "fold": number,
                "fit_months": list(fold.fit_months),
                "eval_months": list(fold.eval_months),
                "rows": len(ids),
                "fraud": int(data.labels[chosen].sum()),
                "legitimate": int((data.labels[chosen] == 0).sum()),
                "file": (SAMPLE_DIR / path.name).as_posix(),
                "sha256": _sha256(path),
            }
        )
    return {
        "description": "Stage A training sample per development fold (protocol amendment A1.1)",
        "rule": (
            "all fraud rows of the fold's fit months plus round(fraction x legitimate rows) of "
            "each fit month, drawn without replacement with numpy default_rng([seed, month])"
        ),
        "seed": sample.seed,
        "legitimate_fraction": sample.legitimate_fraction,
        "evaluation_months_sampled": False,
        "row_id": ROW_ID_DEFINITION,
        "dataset_sha256_pinned": project.data.dataset.sha256,
        "months": months_summary,
        "folds": fold_entries,
    }


def render_manifest(manifest: dict[str, Any]) -> str:
    lines = [
        "# Stage A sampling manifest",
        "",
        f"{manifest['description']}. Generated by `python -m fraudguard features stage-a-sample`. "
        "The row identifiers are saved locally under `artifacts/samples/` (DVC cache, never "
        "committed); this file records their counts and SHA-256 so any change is detected.",
        "",
        f"- **Rule:** {manifest['rule']}.",
        f"- **Seed:** {manifest['seed']}; **legitimate fraction:** "
        f"{manifest['legitimate_fraction']:g}. Evaluation months are used in full, never sampled.",
        f"- **Row identifier:** {manifest['row_id']}.",
        "",
        "## Per fit month",
        "",
        "| Month | Rows | Fraud | Legitimate | Legitimate sampled |",
        "|---:|---:|---:|---:|---:|",
    ]
    for month, row in manifest["months"].items():
        lines.append(
            f"| {month} | {row['rows']:,} | {row['fraud']:,} | {row['legitimate']:,} | "
            f"{row['legitimate_sampled']:,} |"
        )
    lines += [
        "",
        "## Per fold",
        "",
        "| Fold | Fit months | Evaluation month | Sample rows | Fraud | Legitimate | SHA-256 |",
        "|---:|---|---|---:|---:|---:|---|",
    ]
    for fold in manifest["folds"]:
        lines.append(
            f"| {fold['fold']} | {', '.join(map(str, fold['fit_months']))} | "
            f"{', '.join(map(str, fold['eval_months']))} | {fold['rows']:,} | {fold['fraud']:,} "
            f"| {fold['legitimate']:,} | `{fold['sha256'][:16]}...` |"
        )
    return "\n".join(lines) + "\n"


def write_stage_a_samples(project: Project, config: TrainingConfig) -> dict[str, Any]:
    """Build the samples and write the committed manifest (JSON and Markdown)."""
    manifest = build_stage_a_samples(project, config)
    json_path = project.path(MANIFEST_JSON)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    project.path(MANIFEST_MD).write_text(render_manifest(manifest), encoding="utf-8", newline="\n")
    return manifest


def load_stage_a_sample(project: Project, fold: int) -> np.ndarray:
    """A fold's saved Stage A identifiers, after checking them against the manifest."""
    manifest = json.loads(project.path(MANIFEST_JSON).read_text("utf-8"))
    entry = next((f for f in manifest["folds"] if f["fold"] == fold), None)
    if entry is None:
        raise SampleIntegrityError(f"fold {fold} is not in the Stage A manifest")
    path = project.path(entry["file"])
    if not path.is_file():
        raise SampleIntegrityError(f"{entry['file']} is missing; run the stage_a_sample stage")
    if _sha256(path) != entry["sha256"]:
        raise SampleIntegrityError(f"{entry['file']} does not match its manifest SHA-256")
    return np.load(path, allow_pickle=False)
