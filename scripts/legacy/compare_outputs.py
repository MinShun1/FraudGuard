"""Compare the reproduced legacy notebook with the original, number by number.

Run from the repository root (main environment) after reproduce_notebook.py:

    uv run python scripts/legacy/compare_outputs.py

Inputs: the original notebook and artifacts/legacy/credit-fraud-analytics.reproduced.ipynb.
Output: reports/legacy/reproduction_report.md (aggregate numbers only; lines from cells that
display raw data rows are never copied into the report).

Rules: data-preparation cells (before the first modelling cell) must match exactly. Modelling
cells may differ by at most 0.005 absolute or 0.5% relative per number, because the exact
library versions of the original Kaggle run are unknown. Logs, timings and warnings are ignored.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / "2_Notebook" / "credit-fraud-analytics.ipynb"
REPRODUCED = ROOT / "artifacts" / "legacy" / "credit-fraud-analytics.reproduced.ipynb"
METADATA = ROOT / "artifacts" / "legacy" / "run_metadata.json"
REPORT = ROOT / "reports" / "legacy" / "reproduction_report.md"

FIRST_MODEL_CELL = 22  # cells before this index are data preparation and must match exactly
DATA_DISPLAY_CELLS = frozenset({5, 6, 9})  # df.info(), df.head(), df.describe(): never quoted
ABS_TOL = 0.005
REL_TOL = 0.005
# Below this relative difference a mismatch is labelled "floating-point precision" in the
# report. The label is informational only: it does not change any pass/fail status.
FLOAT_PRECISION = 1e-12
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?")
IGNORED = re.compile(r"^\s*(\[CV\]|\[LightGBM\]|Fitting \d+ folds|You can set|And if memory)")

# (label, cell index, regex, occurrence, group)
HEADLINES: tuple[tuple[str, int, str, int, int], ...] = (
    ("Rows in Base.csv", 5, r"RangeIndex: (\d+) entries", 0, 1),
    ("Fraud cases in Base.csv", 8, r"Number of fradulent examples:\s+(\d+)", 0, 1),
    ("Notebook test set rows (months 5-7)", 7, r"Validation shape: \((\d+), 31\)", 0, 1),
    ("Notebook test set fraud cases", 7, r"Jumlah fraud di val: (\d+)", 0, 1),
    ("Training rows after undersampling", 16, r"Train shape: \((\d+), 31\)", 0, 1),
    ("Validation rows after undersampling", 16, r"Test shape : \((\d+), 31\)", 0, 1),
    ("Tuned CatBoost: best parameters", 26, r"Best Params: (.+)$", 0, 1),
    ("Tuned CatBoost: CV precision", 26, r"Best Precision \(CV\): ([\d.]+)", 0, 1),
    ("Validation ROC-AUC (tuned CatBoost)", 28, r"^ROC-AUC: ([\d.]+)$", 0, 1),
    (
        "Threshold for validation precision >= 0.55",
        28,
        r"Threshold with Precision .+?: ([\d.]+)",
        0,
        1,
    ),
    ("Validation recall at that threshold", 28, r"Precision: [\d.]+, Recall: ([\d.]+)", 0, 1),
    ("Validation cost reduction (%)", 28, r"Expected cost reduced by: ([\d.]+)%", 0, 1),
    ("Test ROC-AUC (notebook test set)", 31, r"^ROC-AUC: ([\d.]+)$", 0, 1),
    ("Test fraud recall at threshold 0.5", 31, r"^\s+1\s+[\d.]+\s+([\d.]+)", 0, 1),
    ("Test fraud precision at threshold 0.073", 31, r"^\s+1\s+([\d.]+)", 1, 1),
    ("Test fraud recall at threshold 0.073", 31, r"^\s+1\s+[\d.]+\s+([\d.]+)", 1, 1),
    ("Test cost at threshold 0.5 (Rp)", 31, r"Expected Cost: Rp([\d,]+)", 0, 1),
    ("Test cost at threshold 0.073 (Rp)", 31, r"Expected Cost: Rp([\d,]+)", 1, 1),
    (
        "Two-layer review cost, best on validation (Rp)",
        29,
        r"Best Review system:.*cost=Rp([\d,]+)",
        0,
        1,
    ),
    ("Two-layer review cost, best on test (Rp)", 32, r"Best Review system:.*cost=Rp([\d,]+)", 0, 1),
    ("Pyomo thresholds (review_t, auto_t)", 34, r"review_t=([\d.]+, auto_t=[\d.]+)", 0, 1),
    ("Final review-layer cost (Rp)", 35, r"Review-layer cost=Rp([\d,]+)", 0, 1),
)
BENCHMARK_ROW = re.compile(
    r"^(\w+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)$"
)  # model, precision, recall, f1, roc_auc, cost


@dataclass
class CellComparison:
    index: int
    title: str
    status: str  # identical | close | different | no output
    n_numbers: int = 0
    max_abs_diff: float = 0.0
    max_rel_diff: float = 0.0
    examples: list[tuple[str, str]] = field(default_factory=list)
    comparable: bool = True  # False when the number of printed values differs

    @property
    def float_precision_only(self) -> bool:
        """A failed cell whose numbers differ only by floating-point rounding."""
        return (
            self.status == "different"
            and self.comparable
            and self.n_numbers > 0
            and self.max_rel_diff < FLOAT_PRECISION
        )

    @property
    def label(self) -> str:
        return (
            f"{self.status} (floating-point precision)"
            if self.float_precision_only
            else self.status
        )


def _text(value: Any) -> str:
    return "".join(value) if isinstance(value, list) else str(value or "")


def output_lines(cell: dict[str, Any]) -> list[str]:
    """Printed text of a code cell (stdout and results), without logs, timings or warnings."""
    lines: list[str] = []
    for output in cell.get("outputs", []):
        kind = output.get("output_type")
        if kind == "stream" and output.get("name") == "stdout":
            text = _text(output.get("text"))
        elif kind == "execute_result":
            text = _text(output.get("data", {}).get("text/plain"))
        else:
            continue  # stderr warnings, figures and errors are not compared
        lines += [line.rstrip() for line in text.splitlines() if line.strip()]
    return [line for line in lines if not IGNORED.match(line)]


def numbers(lines: list[str]) -> list[float]:
    values: list[float] = []
    for line in lines:
        for token in NUMBER.findall(line):
            cleaned = token.replace(",", "").rstrip(".")
            if cleaned not in ("", "-"):
                values.append(float(cleaned))
    return values


def cell_title(cell: dict[str, Any]) -> str:
    for line in _text(cell.get("source")).splitlines():
        stripped = line.strip().strip('"').strip()
        if stripped and not stripped.startswith("#"):
            return stripped[:70]
    return "(no title)"


def compare_cell(
    index: int, original: dict[str, Any], reproduced: dict[str, Any]
) -> CellComparison:
    title = cell_title(original)
    old, new = output_lines(original), output_lines(reproduced)
    if not old and not new:
        return CellComparison(index, title, "no output")
    if old == new:
        return CellComparison(index, title, "identical", n_numbers=len(numbers(old)))
    old_numbers, new_numbers = numbers(old), numbers(new)
    examples = [(a, b) for a, b in zip(old, new, strict=False) if a != b][:3]
    if index in DATA_DISPLAY_CELLS:
        examples = []  # these cells print raw rows; never quote them
    if len(old_numbers) != len(new_numbers):
        return CellComparison(
            index, title, "different", len(old_numbers), examples=examples, comparable=False
        )
    abs_diffs = [abs(a - b) for a, b in zip(old_numbers, new_numbers, strict=True)]
    rel_diffs = [d / max(abs(a), 1e-12) for d, a in zip(abs_diffs, old_numbers, strict=True)]
    max_abs = max(abs_diffs, default=0.0)
    max_rel = max(rel_diffs, default=0.0)
    if index < FIRST_MODEL_CELL:
        close = max_abs == 0.0
    else:
        close = all(d <= ABS_TOL or r <= REL_TOL for d, r in zip(abs_diffs, rel_diffs, strict=True))
    status = "close" if close else "different"
    return CellComparison(index, title, status, len(old_numbers), max_abs, max_rel, examples)


def extract(
    cells: list[dict[str, Any]], index: int, pattern: str, occurrence: int, group: int
) -> str | None:
    if index >= len(cells):
        return None
    matches = [
        match.group(group)
        for line in output_lines(cells[index])
        if (match := re.search(pattern, line))
    ]
    return matches[occurrence] if occurrence < len(matches) else None


def benchmark(cells: list[dict[str, Any]]) -> dict[str, tuple[str, ...]]:
    rows = {}
    if len(cells) > 24:
        for line in output_lines(cells[24]):
            if match := BENCHMARK_ROW.match(line.strip()):
                rows[match.group(1)] = match.groups()[1:]
    return rows


def _difference(original: str | None, reproduced: str | None) -> tuple[str, str]:
    if original is None or reproduced is None:
        return "-", "missing"
    if original == reproduced:
        return "0", "yes"
    try:
        a = float(original.replace(",", ""))
        b = float(reproduced.replace(",", ""))
    except ValueError:
        return "-", "no"
    return f"{b - a:+,.6g}", "no"


def render(
    comparisons: list[CellComparison],
    original_cells: list[dict[str, Any]],
    reproduced_cells: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> str:
    counts = {status: 0 for status in ("identical", "close", "different", "no output")}
    for item in comparisons:
        counts[item.status] += 1
    float_only = sum(item.float_precision_only for item in comparisons)
    float_note = f" ({float_only} of them only at floating-point precision)" if float_only else ""
    packages = ", ".join(f"{k} {v}" for k, v in sorted(metadata.get("packages", {}).items()))
    lines = [
        "# Legacy notebook reproduction report",
        "",
        "Re-run of `2_Notebook/credit-fraud-analytics.ipynb` (unchanged original) in the pinned "
        "legacy environment, compared number by number with the original outputs. Reproducing "
        "these numbers shows that the legacy results are reproducible; it does **not** make them "
        "valid estimates of performance on unseen data (see `docs/audit/phase0_repository_audit.md`).",
        "",
        "## Run",
        "",
        f"- Started (UTC): {metadata.get('started_utc', 'unknown')}; "
        f"runtime: {metadata.get('elapsed_seconds', 0) / 60:.1f} min",
        f"- Python {metadata.get('python', '?')} on {metadata.get('platform', '?')}",
        f"- Packages: {packages or 'unknown'}",
        f"- Only change to the copy: cell {metadata.get('patch', {}).get('cell_index', '?')}, "
        f"data path `{metadata.get('patch', {}).get('replaced', '?')}` replaced by "
        f"`{metadata.get('patch', {}).get('with', '?')}`",
        f"- Original notebook unchanged after the run: "
        f"{'yes' if metadata.get('original_unchanged_after_run') else 'NO'}",
        "",
        "## Result",
        "",
        f"- Cells with identical output: {counts['identical']}",
        f"- Cells within tolerance: {counts['close']}",
        f"- Cells with differences beyond tolerance: {counts['different']}{float_note}",
        f"- Cells without output: {counts['no output']}",
        "",
        "Tolerance: data-preparation cells must match exactly; modelling cells may differ by "
        f"{ABS_TOL} absolute or {REL_TOL:.1%} relative per number. Logs, timings and warnings "
        "are ignored. A failed cell whose values differ by less than "
        f"{FLOAT_PRECISION:g} relative is labelled 'floating-point precision'; the label is "
        "informational and does not change the pass/fail rules.",
        "",
        "## Headline numbers",
        "",
        "| Item | Original | Reproduced | Difference | Match |",
        "|---|---|---|---|---|",
    ]
    for label, index, pattern, occurrence, group in HEADLINES:
        old = extract(original_cells, index, pattern, occurrence, group)
        new = extract(reproduced_cells, index, pattern, occurrence, group)
        difference, match = _difference(old, new)
        lines.append(f"| {label} | {old or '-'} | {new or '-'} | {difference} | {match} |")

    old_bench, new_bench = benchmark(original_cells), benchmark(reproduced_cells)
    lines += [
        "",
        "## Benchmark (original validation set, threshold 0.5)",
        "",
        "| Model | ROC-AUC original | ROC-AUC reproduced | Cost original (Rp) | Cost reproduced (Rp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for model, values in old_bench.items():
        repro = new_bench.get(model)
        lines.append(
            f"| {model} | {values[3]} | {repro[3] if repro else '-'} "
            f"| {int(values[4]):,} | {f'{int(repro[4]):,}' if repro else '-'} |"
        )

    lines += [
        "",
        "## Cell by cell",
        "",
        "| Cell | Section | Status | Numbers | Max abs diff | Max rel diff |",
        "|---:|---|---|---:|---:|---:|",
    ]
    for item in comparisons:
        lines.append(
            f"| {item.index} | {item.title.replace('|', '/')} | {item.label} | {item.n_numbers} "
            f"| {item.max_abs_diff:.3g} | {item.max_rel_diff:.2e} |"
        )
    detailed = [item for item in comparisons if item.examples]
    if detailed:
        lines += ["", "## Example differences", ""]
        for item in detailed:
            lines.append(
                f"**Cell {item.index}** ({item.label}; largest relative difference "
                f"{item.max_rel_diff:.2e})"
            )
            lines.append("")
            for old_line, new_line in item.examples:
                lines += [
                    f"- original: `{old_line.strip()}`",
                    f"- reproduced: `{new_line.strip()}`",
                ]
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def code_cells(path: Path) -> list[dict[str, Any]]:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return notebook["cells"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reproduced", type=Path, default=REPRODUCED)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args(argv)
    if not args.reproduced.is_file():
        print(f"Reproduced notebook not found: {args.reproduced}", file=sys.stderr)
        return 2
    original_cells = code_cells(ORIGINAL)
    reproduced_cells = code_cells(args.reproduced)
    if len(original_cells) != len(reproduced_cells):
        print("The notebooks have different numbers of cells.", file=sys.stderr)
        return 1
    comparisons = [
        compare_cell(index, old, new)
        for index, (old, new) in enumerate(zip(original_cells, reproduced_cells, strict=True))
        if old.get("cell_type") == "code"
    ]
    metadata = json.loads(METADATA.read_text("utf-8")) if METADATA.is_file() else {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        render(comparisons, original_cells, reproduced_cells, metadata),
        encoding="utf-8",
        newline="\n",
    )
    different = sum(item.status == "different" for item in comparisons)
    print(f"Wrote {args.output} ({different} cell(s) beyond tolerance)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
