"""The Operation Room design: navigation, the Monitoring page, sources of numbers and the font."""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"
sys.path.insert(0, str(APP))

import design  # noqa: E402

PATHS = {
    "Overview": "overview",
    "Screening": "screening",
    "Investigation": "investigation",
    "Performance": "performance",
    "Simulator": "impact",
    "Monitoring": "monitoring",
}


def _page(name: str) -> AppTest:
    script = f"from views import {name}\n{name}.render()\n"
    return AppTest.from_string(script, default_timeout=60).run()


def _text(page: AppTest) -> str:
    return " ".join(
        item.value for item in [*page.markdown, *page.caption, *page.info, *page.warning]
    )


@pytest.fixture(scope="module")
def final() -> dict:
    return json.loads((ROOT / "reports/final/final_evaluation.json").read_text("utf-8"))


@pytest.fixture(scope="module")
def theme() -> dict:
    return tomllib.loads((ROOT / ".streamlit/config.toml").read_text("utf-8"))


# Navigation


def test_all_six_pages_are_in_the_top_navigation(monkeypatch) -> None:
    calls = []
    original = st.navigation

    def record(pages, **options):
        calls.append((pages, options))
        return original(pages, **options)

    monkeypatch.setattr(st, "navigation", record)
    app = AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
    assert not app.exception
    pages, options = calls[0]
    assert options["position"] == "top"
    assert [page.title for page in pages] == list(PATHS)
    # The default page's address is the root of the app.
    assert [page.url_path for page in pages] == ["", *list(PATHS.values())[1:]]
    assert not app.sidebar.children  # nothing depends on a sidebar
    assert "Not for real credit or fraud decisions" in _text(app)


def test_every_page_has_its_own_icon() -> None:
    icons = {path.stem: path.read_text("utf-8") for path in (APP / "static/icons").glob("*.svg")}
    assert set(icons) == set(PATHS.values())
    assert len(set(icons.values())) == len(icons)
    style = design._style(0.0)
    for name in icons:
        assert f'a[data-testid="stTopNavLink"][href$="/{name}"]' in style


# Monitoring


def test_monitoring_says_that_it_is_historical_and_not_live(final) -> None:
    page = _page("monitoring")
    assert not page.exception
    assert "Historical data drift analysis, not live monitoring" in page.info[0].value
    assert "Final evaluation on the BAF benchmark" in page.info[1].value
    text = _text(page)
    for expected in ("does not watch incoming applications", "real time", "It is not live"):
        assert expected in text
    assert page.metric[0].value == f"{final['score_drift']['psi']:.3f}"
    large = sum(row["psi"] > 0.25 for row in final["feature_drift"]["psi"])
    assert page.metric[1].value == f"{large} of {len(final['feature_drift']['psi'])}"


def test_the_drift_analysis_moved_without_losing_content() -> None:
    performance, monitoring = _page("model_performance"), _page("monitoring")
    tabs = [tab.label for tab in performance.tabs]
    assert tabs == ["Detection", "Calibration", "Fairness", "Model selection", "Features"]
    headings = [item.value for item in monitoring.subheader]
    assert {"Fraud rate by month", "Features that moved most"} <= set(headings)
    assert len(monitoring.get("vega_lite_chart")) == 2
    assert "Monitoring page" in _text(performance)


# Where the numbers come from


def test_the_overview_explains_where_its_main_number_comes_from(final) -> None:
    champion = final["models"]["champion"]
    assert champion["detected_fraud"] / final["fraud"] == pytest.approx(champion["recall_at_fpr"])
    page = _page("executive_overview")
    shown = f"{champion['recall_at_fpr']:.1%}"
    assert page.metric[0].value == shown
    source = next(item for item in page.expander if shown in item.label)
    text = " ".join(item.value for item in source.markdown)
    for expected in (
        f"{champion['detected_fraud']:,} fraud cases found",
        f"{final['fraud']:,} fraud cases in the final test",
        "months 6-7",
        "reports/final/final_evaluation.json",
        "synthetic demo",
    ):
        assert expected in text
    assert not page.warning  # no demo numbers here


def test_the_detection_rate_is_described_the_same_way_everywhere(final) -> None:
    champion = final["models"]["champion"]
    rate, name = f"{champion['recall_at_fpr']:.1%}", "Fraud Detection Rate (Recall)"
    counts = f"{champion['detected_fraud']:,} of {final['fraud']:,} fraud cases"
    assert (rate, counts) == ("54.6%", "1,570 of 2,878 fraud cases")
    facts = (
        f"On the final test (months 6-7), the model found {counts}, at a 5% false-positive rate."
    )
    overview, performance = _page("executive_overview"), _page("model_performance")
    assert (overview.metric[0].label, overview.metric[0].value) == (name, rate)
    assert performance.subheader[0].value == f"{name}: {rate}"
    assert facts in _text(overview) and facts in _text(performance)
    readme = " ".join((ROOT / "README.md").read_text("utf-8").split())
    assert f"| {name} at a 5% false-positive rate | **{rate}**" in readme
    assert "found 1,570 of the 2,878 fraud cases in months 6-7" in readme


@pytest.mark.parametrize("name", ["fraud_screening", "investigation"])
def test_demo_pages_never_carry_the_label_of_the_final_test(name: str) -> None:
    page = _page(name)
    assert "not how well it performs" in page.warning[0].value
    assert not page.info


def test_simulator_results_are_named_as_synthetic() -> None:
    page = _page("business_impact")
    assert "Result on synthetic demo data" in [item.value for item in page.subheader]


def test_each_kind_of_number_has_its_own_stamp() -> None:
    stamps = {kind: design.stamp(*text, kind=kind) for kind, text in design.SOURCES.items()}
    assert len(set(stamps.values())) == 4
    style = (APP / "static/style.css").read_text("utf-8")
    assert all(f".fg-stamp.{kind}" in style for kind in stamps)


def test_a_score_is_called_an_estimate_and_not_proof() -> None:
    assert "estimate, not proof of fraud" in _text(_page("investigation"))


# Theme and font


def test_the_display_font_is_local_licensed_and_has_a_fallback(theme) -> None:
    [face] = theme["theme"]["fontFaces"]
    font = ROOT / face["url"]
    assert font.read_bytes()[:4] == b"\x00\x01\x00\x00"  # TrueType
    licence = (font.parent / "OFL.txt").read_text("utf-8")
    assert "SIL OPEN FONT LICENSE Version 1.1" in licence and "Barlow Project Authors" in licence
    assert theme["server"]["enableStaticServing"] is True
    first, *fallbacks = theme["theme"]["headingFont"].split(", ")
    assert first == face["family"] and fallbacks[-1] == "sans-serif"


def test_the_look_needs_no_outside_server(theme) -> None:
    style = (APP / "static/style.css").read_text("utf-8")
    assert "http" not in style and "@import" not in style
    assert "http" not in json.dumps(theme["theme"])


def _contrast(first: str, second: str) -> float:
    def luminance(colour: str) -> float:
        parts = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = (p / 12.92 if p <= 0.04045 else ((p + 0.055) / 1.055) ** 2.4 for p in parts)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    light, dark = sorted((luminance(first), luminance(second)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def test_text_and_charts_are_readable(theme) -> None:
    black, ivory = theme["theme"]["backgroundColor"], theme["theme"]["textColor"]
    text = [(ivory, black), (design.INK, design.PAPER), (ivory, "#B51E2B"), ("#C49A52", black)]
    text += [("#E5535D", black), ("#B51E2B", design.PAPER), ("#A79F92", "#1A1918")]
    text += [(colour, black) for colour in design.ACTION_COLOURS]
    assert all(_contrast(*pair) >= 4.5 for pair in text)
    marks = [(colour, black) for colour in design.ON_BLACK.values()]
    marks += [(colour, design.PAPER) for colour in design.ON_PAPER.values()]
    assert all(_contrast(*pair) >= 3 for pair in marks)
