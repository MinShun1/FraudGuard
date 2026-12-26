"""Raw vs mapped missing-code variants and the development-fold comparison."""

from __future__ import annotations

import numpy as np
import pytest

from fraudguard.config import Project
from fraudguard.features.missing_comparison import (
    BALCON,
    compute_missing_comparison,
    render_missing_comparison,
    variant_inputs,
)
from fraudguard.training_config import load_training_config


def test_variants_handle_the_codes_as_named(project: Project, applications) -> None:
    config = load_training_config(project)
    raw, _ = variant_inputs(applications, project, config, "raw")
    mapped, _ = variant_inputs(applications, project, config, "mapped")
    mixed, _ = variant_inputs(applications, project, config, f"mapped_except_{BALCON}")
    coded = applications["bank_months_count"] == -1
    assert coded.any()
    assert (raw.loc[coded, "bank_months_count"] == -1).all()
    assert mapped.loc[coded, "bank_months_count"].isna().all()
    assert mixed.loc[coded, "bank_months_count"].isna().all()
    negative = applications[BALCON] < 0
    assert mapped.loc[negative, BALCON].isna().all()
    np.testing.assert_allclose(
        mixed.loc[negative, BALCON], applications.loc[negative, BALCON], rtol=1e-6
    )
    with pytest.raises(ValueError, match="unknown variant"):
        variant_inputs(applications, project, config, "zero_filled")


def test_comparison_uses_the_training_months_only(data_project: Project) -> None:
    report = compute_missing_comparison(str(data_project.root))
    assert report["scope"]["months_loaded"] == [0, 1, 2, 3, 4]
    assert len(report["results"]) == 2 * 3
    for row in report["results"]:
        assert row["eval_months"] in ([3], [4])
        assert 0 <= row["recall_at_fpr"] <= 1
        assert row["achieved_fpr"] <= report["max_fpr"]
    assert "Descriptive only" in render_missing_comparison(report)
