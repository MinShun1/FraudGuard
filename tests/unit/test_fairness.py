"""Fairness diagnostics by age group."""

from __future__ import annotations

import math

import numpy as np

from fraudguard.config import Project
from fraudguard.evaluation.fairness import age_groups, fpr_ratio, group_rates


def test_group_rates_and_ratio(project: Project) -> None:
    ages = np.array([30, 30, 30, 30, 60, 60, 60, 60])
    labels = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    scores = np.array([0.9, 0.1, 0.9, 0.1, 0.9, 0.9, 0.9, 0.1])
    groups = age_groups(ages, project)
    assert list(groups) == ["<50"] * 4 + [">=50"] * 4
    rates = {rate.group: rate for rate in group_rates(labels, scores, groups, threshold=0.5)}
    assert (rates["<50"].fpr, rates["<50"].recall) == (0.5, 0.5)
    assert (rates[">=50"].fpr, rates[">=50"].recall) == (1.0, 0.5)
    assert fpr_ratio(list(rates.values())) == 0.5


def test_ratio_is_undefined_without_legitimate_rows_or_false_positives() -> None:
    labels = np.array([1, 1, 0, 0])
    groups = np.array(["a", "a", "b", "b"])
    rates = group_rates(labels, np.array([0.9, 0.1, 0.1, 0.1]), groups, threshold=0.5)
    assert math.isnan(next(r.fpr for r in rates if r.group == "a"))
    assert math.isnan(fpr_ratio(rates))
