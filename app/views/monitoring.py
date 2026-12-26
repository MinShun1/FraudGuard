"""Historical data drift: how the benchmark's months differ. Nothing here is live."""

from __future__ import annotations

from typing import Any

import altair as alt
import design
import pandas as pd
import streamlit as st
from shared import FINAL_LABEL, HISTORICAL_LABEL, feature_label, final, report, tiles

STABLE, LARGE = 0.1, 0.25  # the usual reading of a PSI, as in the final report
PERIODS = ("Training, months 0-4", "Development, month 5", "Final test, months 6-7")


def _period(month: int) -> str:
    return PERIODS[0] if month <= 4 else PERIODS[1] if month == 5 else PERIODS[2]


def _fraud_rate(result: dict[str, Any]) -> alt.LayerChart:
    months = [
        {"Month": row["month"], "Fraud rate": row["fraud_rate"]}
        for row in report("data/data_profile.json")["months"]
    ] + [
        {"Month": int(month), "Fraud rate": row["fraud"] / row["rows"]}
        for month, row in result["models"]["champion"]["by_month"].items()
    ]
    frame = pd.DataFrame(months)
    frame["Period"] = frame["Month"].map(_period)
    base = alt.Chart(frame).encode(
        x=alt.X("Month:O", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Fraud rate:Q", axis=alt.Axis(format=".1%", tickCount=5)),
        tooltip=["Month", "Period", alt.Tooltip("Fraud rate:Q", format=".2%")],
    )
    line = base.mark_line(strokeWidth=2, color=design.ON_BLACK["muted"])
    points = base.mark_point(size=120, filled=True, opacity=1).encode(
        color=alt.Color(
            "Period:N",
            scale=alt.Scale(
                domain=list(PERIODS),
                # The same colours as the stamps of the final test and the development estimates.
                range=[design.ON_BLACK["muted"], design.PAPER, design.ON_BLACK["second"]],
            ),
            legend=None,
        ),
        shape=alt.Shape(
            "Period:N",
            scale=alt.Scale(domain=list(PERIODS), range=["circle", "diamond", "square"]),
            legend=None,
        ),
    )
    return (line + points).properties(height=300)


def render() -> None:
    design.header(
        "Risk watch: historical data drift",
        "Monitoring",
        "Did the applications change after the model was trained? This page compares the months of "
        "the benchmark to answer that.",
        "historical",
        HISTORICAL_LABEL,
    )
    result = final()
    score, drift = result["score_drift"], result["feature_drift"]["psi"]
    moved = [row for row in drift if row["psi"] > LARGE]
    design.source_note("final", FINAL_LABEL, key="monitoring")
    tiles(
        [
            ("Change in the model's scores (PSI)", f"{score['psi']:.3f}", "Months 6-7 against month 5"),
            ("Features with a large change", f"{len(moved)} of {len(drift)}", f"PSI above {LARGE}, months 6-7 against the training months"),
        ]
    )  # fmt: skip
    st.write(
        f"The model's scores barely moved between month 5 and months 6-7 (PSI {score['psi']:.3f}). "
        "The fraud rate and several input features did move."
    )
    st.caption(
        "Population stability index (PSI) measures how much the spread of values changed: below "
        f"{STABLE} is usually read as stable, above {LARGE} as a large change."
    )
    st.space("small")
    st.subheader("Fraud rate by month", anchor=False)
    styles = ("training", "development", "final")
    st.html(design.keys([(style, name, "") for style, name in zip(styles, PERIODS, strict=True)]))
    st.altair_chart(_fraud_rate(result), width="stretch")
    st.caption("The vertical axis shows the share of all applications in a month that were fraud.")
    st.space("small")
    st.subheader("Features that moved most", anchor=False)
    st.write("Months 6-7 against the training months.")
    table = pd.DataFrame(drift[:10])
    table["Feature"] = table["feature"].map(feature_label)
    st.altair_chart(design.ranked_bars(table, "psi", "PSI", ".2f", limit=LARGE), width="stretch")
    st.caption(
        f"The dashed line marks a PSI of {LARGE}. The velocity features count recent applications, "
        "so they follow the overall volume."
    )
    st.space("small")
    with st.container(key="paper_monitoring"):
        st.subheader("What this page cannot tell you", anchor=False)
        st.markdown(
            "- **It is not live.** The months are fixed, and the page shows the same results until "
            "a new evaluation is published.\n"
            "- **A change is not an error.** PSI shows that the data moved, not that the model got "
            "worse or that there was more fraud in a group.\n"
            "- **It is a benchmark.** A real bank would need its own monitoring, on its own "
            "applications."
        )
