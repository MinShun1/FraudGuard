"""Tests for scripts/legacy/compare_outputs.py on small synthetic notebook cells."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "compare_outputs", ROOT / "scripts" / "legacy" / "compare_outputs.py"
)
assert _spec is not None and _spec.loader is not None
compare = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = compare  # dataclasses resolve annotations through sys.modules
_spec.loader.exec_module(compare)


def _cell(*stdout: str, stderr: str = "") -> dict:
    outputs = [{"output_type": "stream", "name": "stdout", "text": text} for text in stdout]
    if stderr:
        outputs.append({"output_type": "stream", "name": "stderr", "text": stderr})
    return {"cell_type": "code", "source": '"""\nTitle line\n"""', "outputs": outputs}


def test_numbers_handle_separators_shapes_and_exponents() -> None:
    lines = ["Expected Cost: Rp4,239,500,000", "Train shape: (25647, 31)", "p = 1.986e-149"]
    assert compare.numbers(lines) == [4239500000.0, 25647.0, 31.0, 1.986e-149]


def test_logs_timings_and_warnings_are_ignored() -> None:
    cell = _cell(
        "[CV] END depth=4; total time=  16.6s\nROC-AUC: 0.88\n",
        "[LightGBM] [Info] Total Bins 7222\n",
        stderr="FutureWarning: something\n",
    )
    assert compare.output_lines(cell) == ["ROC-AUC: 0.88"]


def test_identical_close_and_different_model_cells() -> None:
    original = _cell("ROC-AUC: 0.8849\nExpected Cost: Rp1,105,700,000\n")
    assert compare.compare_cell(24, original, original).status == "identical"
    close = _cell("ROC-AUC: 0.8851\nExpected Cost: Rp1,105,700,000\n")
    assert compare.compare_cell(24, original, close).status == "close"
    far = _cell("ROC-AUC: 0.9000\nExpected Cost: Rp1,500,000,000\n")
    result = compare.compare_cell(24, original, far)
    assert result.status == "different"
    assert result.examples


def test_data_preparation_cells_must_match_exactly() -> None:
    original = _cell("Train shape: (25647, 31)\n")
    shifted = _cell("Train shape: (25648, 31)\n")
    assert compare.compare_cell(16, original, shifted).status == "different"


def test_rounding_noise_is_labelled_but_still_fails_the_exact_rule() -> None:
    original = _cell("fraud_bool skewness: 9.363824201536797\n")
    noisy = _cell("fraud_bool skewness: 9.363824201536785\n")
    result = compare.compare_cell(13, original, noisy)
    assert result.status == "different"  # the pre-set exact rule is not relaxed
    assert result.float_precision_only
    assert result.label == "different (floating-point precision)"


def test_changed_structure_is_never_labelled_as_rounding_noise() -> None:
    original = _cell("Train shape: (25647, 31)\n")
    extra = _cell("Train shape: (25647, 31)\nextra 1\n")
    result = compare.compare_cell(16, original, extra)
    assert result.status == "different"
    assert not result.float_precision_only


def test_raw_data_cells_are_never_quoted() -> None:
    original = _cell("   fraud_bool  income\n0           0     0.3\n")
    changed = _cell("   fraud_bool  income\n0           0     0.4\n")
    result = compare.compare_cell(6, original, changed)
    assert result.status == "different"
    assert result.examples == []


def test_headline_extraction_picks_the_requested_occurrence() -> None:
    cells = [_cell() for _ in range(32)]
    cells[31] = _cell("Expected Cost: Rp5,949,350,000\n", "Expected Cost: Rp8,720,300,000\n")
    first = compare.extract(cells, 31, r"Expected Cost: Rp([\d,]+)", 0, 1)
    second = compare.extract(cells, 31, r"Expected Cost: Rp([\d,]+)", 1, 1)
    assert (first, second) == ("5,949,350,000", "8,720,300,000")
    assert compare.extract(cells, 31, r"Expected Cost: Rp([\d,]+)", 2, 1) is None
