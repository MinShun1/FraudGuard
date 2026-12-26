"""The application: every page renders in demo mode, on synthetic data, with its labels."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"
sys.path.insert(0, str(APP))

import demo as demo_module  # noqa: E402

PAGES = ("executive_overview", "fraud_screening", "investigation", "model_performance", "business_impact")  # fmt: skip
SYNTHETIC_PAGES = {"fraud_screening", "investigation", "business_impact"}


def _page(name: str) -> AppTest:
    script = f"from views import {name}\n{name}.render()\n"
    return AppTest.from_string(script, default_timeout=60).run()


@pytest.mark.parametrize("name", PAGES)
def test_every_page_renders_with_its_label(name: str) -> None:
    page = _page(name)
    assert not page.exception
    if name in SYNTHETIC_PAGES:
        assert "synthetic data" in page.warning[0].value
    if name not in {"fraud_screening", "investigation"}:
        assert "Final evaluation on the BAF benchmark" in page.info[0].value


def test_the_overview_shows_the_committed_final_results_and_limits() -> None:
    result = json.loads((ROOT / "reports/final/final_evaluation.json").read_text("utf-8"))
    page = _page("executive_overview")
    champion = result["models"]["champion"]["recall_at_fpr"]
    assert page.metric[0].value == f"{champion:.1%}"
    assert all(item.delta.startswith("[") for item in page.metric)  # every figure has its interval
    assert not any(row["within_capacity"] for row in result["policies"].values())  # stated as text
    text = " ".join(item.value for item in [*page.markdown, *page.caption])
    for expected in ("Over capacity", "Age gap", "known selection leakage", "simulated"):
        assert expected in text


def test_month_5_results_are_labelled_as_development_estimates() -> None:
    page = _page("model_performance")
    assert sum("Development estimates on month 5" in item.value for item in page.info) == 2


def test_the_simulator_reacts_to_its_inputs() -> None:
    page = _page("business_impact")
    before = page.metric[0].value
    page.slider[1].set_value(1).run()
    assert not page.exception
    assert page.metric[0].value != before
    assert float(page.metric[0].value.rstrip("%")) <= 1.0


def test_scoring_one_application_reacts_to_its_details() -> None:
    page = _page("fraud_screening")
    before = float(page.metric[3].value.rstrip("%"))
    page.toggle[0].set_value(True)  # request from another country
    page.toggle[1].set_value(True).run()  # free email provider
    assert not page.exception
    assert float(page.metric[3].value.rstrip("%")) > before


def test_an_empty_selection_is_handled() -> None:
    page = _page("fraud_screening")
    page.button_group[0].set_value([]).run()
    assert not page.exception
    assert any("No application matches" in item.value for item in page.markdown)


def test_every_scenario_has_a_readable_name(project) -> None:
    from shared import scenario_label

    from fraudguard.training_config import load_policy_config

    names = [scenario.name for scenario in load_policy_config(project).scenarios]
    labels = {scenario_label(name) for name in ["headline", *names]}
    assert len(labels) == 14
    assert "Reviews catch 50% of fraud" in labels and "Review capacity 10%" in labels


def test_the_entry_script_runs() -> None:
    assert not AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run().exception


def test_demo_data_is_generated_and_valid(project) -> None:
    from fraudguard.data.schema import validate_frame

    frame = demo_module.synthetic_applications(project.features, 5_000, seed=8)
    again = demo_module.synthetic_applications(project.features, 5_000, seed=8)
    assert frame.equals(again)
    assert 0.01 < frame["fraud_bool"].mean() < 0.03
    assert np.array_equal(frame.columns, project.features.names)
    validate_frame(frame, project.features)


def test_the_app_never_reads_the_dataset() -> None:
    for path in APP.rglob("*.py"):
        text = path.read_text("utf-8")
        for name in ("read_parquet", "read_csv", "load_development_frame", "load_test_frame"):
            assert name not in text, f"{path.name} uses {name}"
