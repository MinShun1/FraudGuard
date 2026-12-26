"""What every page uses: the demo, the committed reports, labels and small helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from demo import Demo, build_demo

from fraudguard.config import Project, load_project

ROOT = Path(__file__).resolve().parents[1]
DEMO_LABEL = (
    "**Demo mode: synthetic data.** The applications, the fraud pattern and this demo model are "
    "made up. They show how FraudGuard works, not how well it performs. The results of the "
    "evaluated model are on the Overview and Performance pages."
)
FINAL_LABEL = (
    "**Final evaluation on the BAF benchmark, months 6-7.** The frozen model was evaluated once, "
    "on months that were not used to train, tune or select it. Numbers in brackets are 95% intervals."
)
DEVELOPMENT_LABEL = (
    "**Development estimates on month 5,** not independent performance. Month 5 also selected "
    "the model."
)
HISTORICAL_LABEL = (
    "**Historical data drift analysis, not live monitoring.** This page compares past months of a "
    "fixed benchmark dataset. It does not watch incoming applications, update in real time or send "
    "alerts."
)
FINAL_SOURCE = "reports/final/final_evaluation.json"
SIMULATED = "Costs are simulated under the stated assumptions, not observed costs or savings."
BASELINE_NOTE = (
    "The original notebook's recipe is a historical baseline with known selection leakage: its "
    "settings were chosen with data from months 5-7. This is not an equal comparison."
)
DETECTION_RATE = "Fraud Detection Rate (Recall)"
METRIC_MEANINGS = {
    "Recall at 5% FPR": (
        "The Fraud Detection Rate: the share of fraud cases found when 5% of legitimate applicants "
        "are wrongly flagged. FPR is the false-positive rate: legitimate applicants flagged by "
        "mistake."
    ),
    "PR-AUC": (
        "How well fraud is ranked above legitimate applications, with the focus on the rare fraud "
        "cases. A random ranking would score about the fraud rate, 0.014."
    ),
    "ROC-AUC": (
        "The chance that a random fraud case gets a higher score than a random legitimate "
        "application. 0.5 is random, 1 is perfect."
    ),
    "95% interval": (
        "The middle 95% of results when the test applications are redrawn at random 1,000 times. "
        "It shows chance in the sample, not how fraud may change later."
    ),
}
CHAMPION_NAME, BASELINE_NAME = "FraudGuard", "Original notebook's recipe"
ACTION_NAMES = ("Approve", "Review", "Decline")
FEATURE_LABELS = {
    "name_email_similarity": "Name and email similarity",
    "prev_address_months_count": "Months at previous address",
    "current_address_months_count": "Months at current address",
    "days_since_request": "Days since request",
    "intended_balcon_amount": "Intended balance transfer",
    "zip_count_4w": "Applications from same zip code, 4 weeks",
    "velocity_6h": "Application velocity, 6 hours",
    "velocity_24h": "Application velocity, 24 hours",
    "velocity_4w": "Application velocity, 4 weeks",
    "bank_branch_count_8w": "Applications at same branch, 8 weeks",
    "date_of_birth_distinct_emails_4w": "Emails with same birth date, 4 weeks",
    "email_is_free": "Free email provider",
    "phone_home_valid": "Valid home phone",
    "phone_mobile_valid": "Valid mobile phone",
    "bank_months_count": "Age of previous account, months",
    "has_other_cards": "Has other cards at the bank",
    "foreign_request": "Request from another country",
    "session_length_in_minutes": "Session length, minutes",
    "device_os": "Device operating system",
    "keep_alive_session": "Stayed logged in",
    "device_distinct_emails_8w": "Emails from same device, 8 weeks",
}


def detection_facts(result: dict[str, Any]) -> str:
    """What the main detection figure counts, in the same words wherever it is shown."""
    found = result["models"]["champion"]["detected_fraud"]
    return (
        f"On the final test (months 6-7), the model found {found:,} of {result['fraud']:,} fraud "
        "cases, at a 5% false-positive rate."
    )


@st.cache_resource
def project() -> Project:
    return load_project(ROOT)


@st.cache_resource(show_spinner="Training the demo model on synthetic data...")
def demo() -> Demo:
    return build_demo(project())


@st.cache_data
def _read(path: str, modified: float) -> dict[str, Any]:
    return json.loads(Path(path).read_text("utf-8"))


def report(relative: str) -> dict[str, Any]:
    """A committed report (aggregate results only)."""
    path = ROOT / "reports" / relative
    return _read(str(path), path.stat().st_mtime)


def final() -> dict[str, Any]:
    return report("final/final_evaluation.json")


def tiles(
    values: list[tuple[str, str, str | None]], *, below: list[str | None] | None = None
) -> None:
    """Label, value and help text of a few figures; they wrap on a narrow screen.

    ``below`` adds a line under each value, such as its 95% interval.
    """
    lines = below or [None] * len(values)
    with st.container(horizontal=True, gap="medium"):
        for (label, value, explanation), line in zip(values, lines, strict=True):
            st.metric(
                label,
                value,
                line,
                delta_color="off",
                delta_arrow="off",
                help=explanation,
                width="content",
            )


def interval(low: float, high: float) -> str:
    return f"[{low:.1%}, {high:.1%}]"


def feature_label(name: str) -> str:
    return FEATURE_LABELS.get(name, name.replace("_", " ").capitalize())


def feature_value(name: str, value: Any) -> str:
    """A feature's value as a person would write it."""
    if pd.isna(value):
        return "Missing"
    kind = project().features.get(name).kind
    if kind == "binary":
        return "Yes" if value else "No"
    if kind == "categorical":
        return str(value)
    return f"{value:,.0f}" if kind == "integer" else f"{value:,.2f}"


def scenario_label(name: str) -> str:
    """A policy scenario in words, from the one assumption it changes."""
    if name == "headline":
        return "Headline assumptions"
    words = {
        "missed_fraud": "Loss from missed fraud",
        "declined_legitimate": "Cost of declining a legitimate applicant",
        "review_cost": "Review cost",
    }
    for start, text in words.items():
        if name.startswith(start):
            return f"{text} {'halved' if name.endswith('half') else 'doubled'}"
    if name.startswith("capacity"):
        return f"Review capacity {name.split('_')[1].removesuffix('pct')}%"
    share = float(".".join(name.split("_")[1:3]))
    return f"Reviews catch {share:.0%} of fraud"


def million(value: float) -> str:
    return f"Rp{value / 1e6:,.1f} million"
