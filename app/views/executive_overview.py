from __future__ import annotations

from typing import Any

import design
import streamlit as st
from shared import (
    BASELINE_NOTE,
    DETECTION_RATE,
    FINAL_LABEL,
    FINAL_SOURCE,
    METRIC_MEANINGS,
    SIMULATED,
    detection_facts,
    final,
    interval,
    million,
    tiles,
)


def _shown(values: dict[str, Any], key: str) -> str:
    return interval(values["intervals"][key]["low"], values["intervals"][key]["high"])


def _detection(result: dict[str, Any]) -> None:
    model, baseline = result["models"]["champion"], result["models"]["notebook_baseline"]
    recall = model["recall_at_fpr"]
    with st.container(key="panel_detection"):
        figure, picture, compare = st.columns([1.25, 1.9, 1], gap="large")
        with figure:
            st.subheader("How well it finds fraud", anchor=False)
            with st.container(key="lead_recall"):
                st.metric(
                    DETECTION_RATE,
                    f"{recall:.1%}",
                    _shown(model, "recall_at_fpr"),
                    delta_color="off",
                    delta_arrow="off",
                    help=METRIC_MEANINGS["Recall at 5% FPR"],
                )
            st.write(detection_facts(result))
        with picture:
            found, mistakes = round(recall * 100), round(model["achieved_fpr"] * 100)
            st.html(
                design.dots(
                    "Of every 100 fraud cases",
                    f"about {found} found, {100 - found} missed",
                    found,
                    "found",
                )
                + design.dots(
                    "Of every 100 legitimate applicants",
                    f"about {mistakes} flagged by mistake, {100 - mistakes} not",
                    mistakes,
                    "mistake",
                )
            )
        with compare:
            tiles(
                [
                    ("Same measure, original notebook's recipe", f"{baseline['recall_at_fpr']:.1%}", None),
                    ("ROC-AUC", f"{model['roc_auc']:.3f}", METRIC_MEANINGS["ROC-AUC"]),
                ],
                below=[
                    _shown(baseline, "recall_at_fpr"),
                    "[{low:.3f}, {high:.3f}]".format(**model["intervals"]["roc_auc"]),
                ],
            )  # fmt: skip
            st.caption(BASELINE_NOTE)
        with st.expander(f"Where does {recall:.1%} come from?"):
            st.markdown(
                f"- **What it is:** the {DETECTION_RATE} on the final test, when 5% of legitimate "
                "applicants are wrongly flagged.\n"
                f"- **Calculation:** {model['detected_fraud']:,} fraud cases found, divided by "
                f"{result['fraud']:,} fraud cases in the final test, is {recall:.2%}.\n"
                f"- **Data:** {result['rows']:,} applications from months 6-7 of the BAF benchmark, "
                "evaluated once. No result on this page comes from the synthetic demo or from "
                "month 5.\n"
                f"- **Source file:** `{FINAL_SOURCE}`, written by the evaluation run and read by "
                "this page. The value is `models.champion.recall_at_fpr`.\n"
                f"- **95% interval:** {METRIC_MEANINGS['95% interval']}"
            )


def _policy(result: dict[str, Any]) -> None:
    policy, simple = result["policies"]["headline"], result["simple_baselines"]
    counts = policy["counts"]
    approved = 1 - policy["review_share"] - policy["decline_share"]
    declined = "[{low:.2%}, {high:.2%}]".format(**policy["intervals"]["decline_share"])

    def cases(action: str) -> str:
        row = counts[action]
        return f"{row['fraud']:,} fraud cases and {row['legitimate']:,} legitimate applicants"

    left, right = st.columns([1.5, 1], gap="large")
    with left:
        st.subheader("What the decision policy does", anchor=False)
        st.html(
            design.lanes(
                [
                    ("Approve", f"{approved:.1%}", "", "No further check, so fraud here is missed.", cases("approve")),
                    ("Review", f"{policy['review_share']:.1%}", _shown(policy, "review_share"), "A person looks at it.", cases("review")),
                    ("Decline", f"{policy['decline_share']:.2%}", declined, "The policy recommends a refusal.", cases("decline")),
                ]
            )
        )  # fmt: skip
        tiles(
            [
                (
                    "Fraud caught by the policy (expected)",
                    f"{policy['fraud_caught']:.1%}",
                    "Assumes that a review catches 90% of the fraud it sees",
                )
            ],
            below=[_shown(policy, "fraud_caught")],
        )
        st.caption("This assumes that a review catches 90% of the fraud it sees.")
    with right:
        st.subheader("Simulated cost", anchor=False)
        cost = policy["intervals"]["simulated_cost_per_1000"]
        tiles(
            [("Cost per 1,000 applications", million(policy["simulated_cost_per_1000"]), None)],
            below=[f"[{cost['low'] / 1e6:.1f}, {cost['high'] / 1e6:.1f}]"],
        )
        rows = [
            ("FraudGuard policy", policy, "main"),
            ("Review the 5% with the highest scores", simple["review_top_share"], ""),
            ("Approve every application", simple["approve_all"], ""),
        ]
        st.html(
            design.bars(
                [
                    (name, row["simulated_cost_per_1000"], million(row["simulated_cost_per_1000"]), kind)
                    for name, row, kind in rows
                ]
            )
        )  # fmt: skip
        st.caption(SIMULATED)


def _limits(result: dict[str, Any]) -> None:
    policy = result["policies"]["headline"]
    older, younger = (
        next(row for row in result["fairness"]["at_5pct_fpr"] if row["group"] == name)
        for name in (">=50", "<50")
    )
    with st.container(key="paper_limits"):
        st.subheader("Known limits", anchor=False)
        capacity, age, benchmark = st.columns(3, gap="large")
        with capacity:
            st.markdown("#### Over capacity")
            st.html(
                design.bars(
                    [
                        ("Sent to review", policy["review_share"], f"{policy['review_share']:.1%}", "main"),
                        ("Capacity it was set for", policy["review_capacity"], f"{policy['review_capacity']:.1%}", ""),
                    ]
                )
            )  # fmt: skip
            st.markdown(
                "The policy sent more applications to review than it was set for. Fixed thresholds "
                "cannot hold a limit when the fraud rate rises."
            )
        with age:
            st.markdown("#### Age gap")
            st.html(
                design.bars(
                    [
                        ("Flagged by mistake, aged 50 or over", older["fpr"], f"{older['fpr']:.1%}", "main"),
                        ("Flagged by mistake, under 50", younger["fpr"], f"{younger['fpr']:.1%}", ""),
                    ]
                )
            )  # fmt: skip
            st.markdown(
                "Legitimate applicants aged 50 or over were flagged "
                f"{older['fpr'] / younger['fpr']:.1f} times as often as younger ones. This gap is "
                "not corrected."
            )
        with benchmark:
            st.markdown("#### Benchmark data")
            st.markdown(
                "BAF is a synthetic dataset generated from real applications. These results say "
                "nothing certain about a real bank."
            )
            st.markdown(
                "A score is an estimate, not proof. Most applications that the policy sends to "
                "review are legitimate."
            )


def _sources() -> None:
    st.subheader("Three kinds of numbers in this app", anchor=False)
    columns = st.columns(3, gap="large")
    texts = {
        "final": (
            "How the frozen model did on the BAF benchmark, on months that were not used to train, "
            "tune or select it. Shown on this page, in Performance, in Monitoring and under Frozen policies in "
            "the Simulator."
        ),
        "development": (
            "Results on month 5. That month also selected the model, so they are not independent "
            "performance. Shown only in Performance, under Model selection and Features."
        ),
        "demo": (
            "Applications and a small model that are made up for this app. Shown in Screening, "
            "Investigation and the Simulator. They say nothing about how well FraudGuard performs."
        ),
    }
    for column, (source, text) in zip(columns, texts.items(), strict=True):
        with column:
            st.html(design.stamp(*design.SOURCES[source], kind=source))
            st.write(text)


def render() -> None:
    design.header(
        "Operation control room",
        "Executive overview",
        "FraudGuard scores bank account applications for fraud and recommends one of three "
        "actions: approve, send to manual review, or decline.",
        "final",
        FINAL_LABEL,
    )
    result = final()
    _detection(result)
    st.space("medium")
    _policy(result)
    st.space("medium")
    _limits(result)
    st.space("medium")
    _sources()
