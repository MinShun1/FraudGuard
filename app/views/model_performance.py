from __future__ import annotations

from typing import Any

import altair as alt
import design
import pandas as pd
import streamlit as st
from shared import (
    BASELINE_NAME,
    BASELINE_NOTE,
    CHAMPION_NAME,
    DETECTION_RATE,
    DEVELOPMENT_LABEL,
    FINAL_LABEL,
    METRIC_MEANINGS,
    detection_facts,
    feature_label,
    final,
    report,
)

MODELS = {"champion": CHAMPION_NAME, "notebook_baseline": BASELINE_NAME}
METRICS = {"recall_at_fpr": "Recall at 5% FPR", "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC"}


def _table(rows: list[dict[str, Any]], formats: dict[str, str] | None = None) -> None:
    frame = pd.DataFrame(rows)
    st.dataframe(
        frame.style.format(formats) if formats else frame, hide_index=True, width="stretch"
    )


def _finding(headline: str, text: str) -> None:
    """The one thing to remember from a tab, before its evidence."""
    st.subheader(headline, anchor=False)
    st.write(text)


def _detection(result: dict[str, Any]) -> None:
    models, lead = result["models"], result["champion_minus_baseline"]
    champion, gain = models["champion"], lead["recall_at_fpr"]
    _finding(
        f"{DETECTION_RATE}: {champion['recall_at_fpr']:.1%}",
        f"{detection_facts(result)} The original notebook's recipe found {models['notebook_baseline']['recall_at_fpr']:.1%}. "
        f"The difference is {gain['difference'] * 100:.1f} percentage points "
        f"[{gain['low'] * 100:.1f}, {gain['high'] * 100:.1f}].",
    )

    def cell(value: float, bounds: dict[str, float], sign: str = "") -> str:
        return (
            f"{value:{sign}.4f} [{bounds['low']:{sign}.4f}, {bounds['high']:{sign}.4f}]"
            if bounds
            else f"{value:.4f}"
        )

    _table(
        [
            {"Metric": title}
            | {
                name: cell(models[key][metric], models[key]["intervals"][metric])
                for key, name in MODELS.items()
            }
            | {"Difference": cell(lead[metric]["difference"], lead[metric], "+")}
            for metric, title in METRICS.items()
        ]
    )
    st.caption(f"Numbers in brackets are 95% intervals. {BASELINE_NOTE}")
    with st.container(key="paper_glossary"):
        st.markdown("#### What these terms mean")
        st.html(design.terms(METRIC_MEANINGS))
    st.space("small")
    st.subheader("Fraud found against false alarms", anchor=False)
    st.write(
        "Moving right, more legitimate applicants are flagged by mistake. Moving up, more fraud is "
        "found."
    )
    curve = pd.DataFrame(
        [
            {"Model": name, "False-positive rate": 0.0, "Fraud found": 0.0}
            for name in MODELS.values()
        ]
        + [
            {"Model": name, "False-positive rate": row["fpr"], "Fraud found": row["recall"]}
            for key, name in MODELS.items()
            for row in models[key]["roc_curve"]
            if row["fpr"] <= 0.2
        ]
    )
    colour = design.ON_BLACK
    lines = (
        alt.Chart(curve)
        .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=50))
        .encode(
            x=alt.X("False-positive rate:Q", axis=alt.Axis(format="%", tickCount=5)),
            y=alt.Y("Fraud found:Q", axis=alt.Axis(format="%", tickCount=5)),
            color=alt.Color(
                "Model:N",
                sort=None,
                scale=alt.Scale(
                    domain=list(MODELS.values()), range=[colour["main"], colour["second"]]
                ),
                legend=None,
            ),
            tooltip=[
                "Model",
                alt.Tooltip("False-positive rate:Q", format=".1%"),
                alt.Tooltip("Fraud found:Q", format=".1%"),
            ],
        )
        .properties(height=340)
    )
    st.html(design.keys([("main", CHAMPION_NAME, ""), ("second", BASELINE_NAME, "")]))
    st.altair_chart(lines, width="stretch")

    row = next(
        item
        for item in models["notebook_baseline"]["notebook_thresholds"]
        if item["threshold"] == 0.073
    )
    st.subheader("Why the original threshold misled", anchor=False)
    st.write(
        f"The original notebook used a threshold of 0.073. It finds {row['recall']:.0%} of fraud, "
        f"but it flags {row['flagged_share']:.0%} of all applications, and only "
        f"{row['precision']:.1%} of those are fraud. High recall alone says little."
    )
    st.subheader("By month", anchor=False)
    _table(
        [
            {
                "Month": month,
                "Applications": item["rows"],
                "Fraud": item["fraud"],
                **{title: item[key] for key, title in METRICS.items()},
            }
            for month, item in models["champion"]["by_month"].items()
        ],
        {"Applications": "{:,}", "Fraud": "{:,}"} | dict.fromkeys(METRICS.values(), "{:.4f}"),
    )


def _calibration(result: dict[str, Any]) -> None:
    calibration = result["calibration"]
    table = pd.DataFrame(calibration["reliability"])
    limit = float(max(table["mean_probability"].max(), table["fraud_rate"].max())) * 1.05
    colour = design.ON_BLACK
    axis = alt.Axis(format="%", tickCount=6)
    line = (
        alt.Chart(pd.DataFrame({"x": [0, limit], "y": [0, limit]}))
        .mark_line(strokeDash=[4, 4], color=colour["muted"])
        .encode(x="x:Q", y="y:Q")
    )
    points = (
        alt.Chart(table)
        .mark_circle(size=90, color=colour["main"], opacity=1)
        .encode(
            x=alt.X("mean_probability:Q", title="Predicted fraud rate", axis=axis),
            y=alt.Y("fraud_rate:Q", title="Observed fraud rate", axis=axis),
            tooltip=[
                alt.Tooltip("rows:Q", title="Applications", format=","),
                alt.Tooltip("mean_probability:Q", title="Predicted", format=".2%"),
                alt.Tooltip("fraud_rate:Q", title="Observed", format=".2%"),
            ],
        )
    )
    _finding(
        "On average, predicted and observed fraud rates are close",
        f"The average predicted probability was {calibration['mean_predicted']:.2%}; the actual "
        f"fraud rate was {calibration['fraud_rate']:.2%}.",
    )
    st.altair_chart((line + points).properties(height=340), width="stretch")
    st.caption(
        "Calibration asks whether a score of 10% really means fraud in about 10 of 100 such "
        "applications. Each point is one of ten equal groups of applications. On the dashed line, the predicted rate equals the "
        "observed one."
    )


def _fairness(result: dict[str, Any]) -> None:
    fairness, bounds = result["fairness"], result["fairness"]["fpr_ratio_interval"]
    _finding(
        "Older applicants are flagged by mistake more often",
        f"Legitimate applicants aged 50 or over are flagged {1 / fairness['fpr_ratio']:.1f} times "
        "as often as younger ones.",
    )
    _table(
        [
            {
                "Age": "50 or over" if row["group"].startswith(">=") else "Under 50",
                "Applications": row["rows"],
                "Fraud": row["fraud"],
                "Legitimate flagged": row["fpr"],
                "Fraud found": row["recall"],
                "Legitimate reviewed by the policy": policy["legitimate_reviewed"],
            }
            for row, policy in zip(fairness["at_5pct_fpr"], fairness["policy"], strict=True)
        ],
        {"Applications": "{:,}", "Fraud": "{:,}"}
        | dict.fromkeys(
            ("Legitimate flagged", "Fraud found", "Legitimate reviewed by the policy"), "{:.1%}"
        ),
    )
    st.write(
        f"The ratio between the two false-positive rates is {fairness['fpr_ratio']:.2f} "
        f"[{bounds['low']:.2f}, {bounds['high']:.2f}]; 1 would mean equal treatment. Age is one of "
        "the model's features. The policy has no separate thresholds per group, and the gap is "
        "reported here, not corrected."
    )


def _selection() -> None:
    design.source_note("development", DEVELOPMENT_LABEL, key="selection")
    _finding(
        "The simplest of the tied finalists was chosen",
        "The differences between the six finalists were too small to separate them on recall.",
    )
    selection = report("models/selection.json")
    baseline = report("models/notebook_baseline.json")
    names = {"gradient_boosting": "GradientBoosting", "xgboost": "XGBoost"}
    training = {
        "s1": "original recipe, corrected",
        "s2": "all training data",
        "s3": "undersampled",
    }
    rows = []
    for name, item in selection["finalists"].items():
        family, approach = name.split("/")
        chosen = " (chosen)" if name == selection["champion"] else ""
        rows.append(
            {"Model": f"{names[family]}, {training[approach]}{chosen}"}
            | {title: item["metrics"][key] for key, title in METRICS.items()}
        )
    rows.append(
        {"Model": BASELINE_NAME}
        | {title: baseline["metrics"][key] for key, title in METRICS.items()}
    )
    rows.sort(key=lambda row: -row["Recall at 5% FPR"])
    _table(rows, dict.fromkeys(METRICS.values(), "{:.4f}"))
    st.write(
        "The rule fixed in advance treats the six finalists as tied on recall. It then compares "
        "PR-AUC and picks the simplest pipeline among those still tied. That is why the chosen "
        "model does not have the highest recall."
    )
    st.caption(BASELINE_NOTE)


def _features() -> None:
    design.source_note("development", DEVELOPMENT_LABEL, key="features")
    _finding(
        "What the model relied on most",
        "The twelve features with the largest share of all contributions to the scores.",
    )
    importance = pd.DataFrame(
        report("decision/decision.json")["explanations"]["global_importance"][:12]
    )
    importance["Feature"] = importance["feature"].map(feature_label)
    st.altair_chart(
        design.ranked_bars(importance, "share", "Share of all contributions", ".0%"),
        width="stretch",
    )
    st.caption(
        "Average size of each feature's contribution to the score (TreeSHAP). It shows how the "
        "model used a feature, not what causes fraud."
    )


def render() -> None:
    design.header(
        "Intelligence briefing",
        "Model performance",
        "How good is the model, whom does it treat differently, and how was it chosen? Each tab "
        "names the data behind its numbers.",
    )
    result = final()
    names = ["Detection", "Calibration", "Fairness", "Model selection", "Features"]
    detection, calibration, fairness, selection, features = st.tabs(names)
    with detection:
        design.source_note("final", FINAL_LABEL, key="detection")
        _detection(result)
    with calibration:
        design.source_note("final", FINAL_LABEL, key="calibration")
        _calibration(result)
    with fairness:
        design.source_note("final", FINAL_LABEL, key="fairness")
        _fairness(result)
    with selection:
        _selection()
    with features:
        _features()
    st.caption("How the data changed from month to month is on the Monitoring page.")
