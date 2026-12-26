"""Why one application got its score: the decision, the strongest reasons as a chart, a table."""

from __future__ import annotations

import altair as alt
import design
import numpy as np
import pandas as pd
import streamlit as st
from shared import ACTION_NAMES, demo, feature_label, feature_value

from fraudguard.decision.explain import explain
from fraudguard.decision.policy import decide

TOP = 10
MEANINGS = (
    "No further check.",
    "Send it to a person for manual review.",
    "Refuse the application.",
)


def show_decision(application: pd.DataFrame, *, key: str, name: str) -> None:
    """Score one application (a one-row frame), recommend an action and explain it."""
    package = demo().package
    policy = package.headline
    probability = package.probabilities(application)
    action = int(decide(probability, policy)[0])
    value = float(probability.values[0])
    table = _reasons(application)
    with design.case_file(key, name):
        decision, reasons = st.columns([1, 1.75], gap="large")
        with decision:
            with st.container(key=f"lead_{key}"):
                st.metric("Fraud probability", f"{value:.1%}")
            st.html(design.threshold_scale(value, policy.review_from, policy.decline_from))
            st.markdown("#### Recommended action")
            st.html(design.stamp(design.STAMPS[action], kind=ACTION_NAMES[action].lower()))
            st.write(f"**{ACTION_NAMES[action]}:** {MEANINGS[action].lower()}")
            st.markdown(
                "**This is an estimate, not proof of fraud.** Flagged applications can be "
                "legitimate, and approved ones can be fraud. A person should check the evidence."
            )
        with reasons:
            st.subheader(f"The {TOP} strongest reasons", anchor=False)
            st.html(
                design.keys(
                    [("raises", "Raises the score", ""), ("lowers", "Lowers the score", "")]
                )
            )
            st.altair_chart(_chart(table), width="stretch", key=f"{key}_chart")
            st.caption(
                "Bars to the right raise the score, bars to the left lower it. They show how the "
                "model used each detail, not what causes fraud."
            )
    with st.expander("Show the reasons as a table"):
        st.dataframe(
            table.style.format({"Contribution": "{:+.2f}"}), hide_index=True, width="stretch"
        )


def _reasons(application: pd.DataFrame) -> pd.DataFrame:
    package = demo().package
    features = package.pipeline.features(application)
    pushes = explain(package.pipeline, package.calibrator, features).contributions.iloc[0]
    pushes = pushes.reindex(pushes.abs().sort_values(ascending=False).index)[:TOP]
    values = application.iloc[0]
    missing = features.iloc[0].isna()
    return pd.DataFrame(
        {
            "Feature": [feature_label(name) for name in pushes.index],
            "Value": [
                "Missing" if missing[name] else feature_value(name, values[name])
                for name in pushes.index
            ],
            "Effect": np.where(pushes > 0, "Raises the score", "Lowers the score"),
            "Contribution": pushes.to_numpy(),
        }
    )


def _chart(table: pd.DataFrame) -> alt.LayerChart:
    frame = table.assign(Detail=table["Feature"] + "|" + table["Value"])
    largest = float(frame["Contribution"].abs().max())
    low = min(float(frame["Contribution"].min()), 0.0)
    chart = (
        alt.Chart(frame)
        .mark_bar(size=16)
        .encode(
            x=alt.X(
                "Contribution:Q",
                title="Effect on the log-odds",
                axis=alt.Axis(tickCount=5),
                # Room for the figure at the end of the longest bars.
                scale=alt.Scale(
                    domain=[low - (0.4 * largest if low else 0), largest * 1.4], nice=False
                ),
            ),
            y=alt.Y(
                "Detail:N",
                sort=None,
                title=None,
                axis=alt.Axis(
                    labelExpr="split(datum.label, '|')",
                    labelLimit=260,
                    labelFontSize=13,
                    ticks=False,
                ),
            ),
            color=alt.Color(
                "Effect:N",
                scale=alt.Scale(
                    domain=["Raises the score", "Lowers the score"],
                    range=[design.ON_PAPER["raises"], design.ON_PAPER["lowers"]],
                ),
                legend=None,
            ),
            tooltip=["Feature", "Value", "Effect", alt.Tooltip("Contribution:Q", format="+.2f")],
        )
    )
    layers = design.end_labels(chart, "Contribution", "+.2f", design.INK)
    return design.paper_chart(layers.properties(height=44 * len(frame) + 70))
