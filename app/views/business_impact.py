from __future__ import annotations

from typing import Any

import design
import pandas as pd
import streamlit as st
from shared import (
    DEMO_LABEL,
    FINAL_LABEL,
    SIMULATED,
    demo,
    final,
    million,
    project,
    scenario_label,
    tiles,
)

from fraudguard.decision.policy import (
    Assumptions,
    Policy,
    approve_all,
    decide,
    fit_policy,
    outcomes,
)
from fraudguard.training_config import load_policy_config

COSTS = {
    "missed_fraud": "Missed fraud",
    "reviews": "Manual reviews",
    "declined_legitimate": "Declined legitimate applicants",
    "total": "Total",
}


def _simulator() -> None:
    design.source_note("demo", DEMO_LABEL, key="simulator")
    defaults = load_policy_config(project()).assumptions.values()
    controls, results = st.columns([1, 1.7], gap="large")
    with controls, st.container(key="panel_assumptions"):
        st.subheader("Assumptions", anchor=False)
        missed = st.number_input("Loss when fraud is approved (Rp)", 100_000, 50_000_000, int(defaults["cost_missed_fraud"]), 500_000)  # fmt: skip
        review = st.number_input("Cost of one manual review (Rp)", 1_000, 1_000_000, int(defaults["cost_review"]), 5_000)  # fmt: skip
        declined = st.number_input("Cost of declining a legitimate applicant (Rp)", 50_000, 20_000_000, int(defaults["cost_declined_legitimate"]), 100_000)  # fmt: skip
        effectiveness = st.slider("Share of fraud a review catches (assumed)", 10, 100, round(defaults["review_effectiveness"] * 100), 5, format="%d%%")  # fmt: skip
        capacity = st.slider("Review capacity, share of applications", 1, 30, round(defaults["review_capacity"] * 100), 1, format="%d%%")  # fmt: skip
    assumptions = Assumptions(missed, review, declined, effectiveness / 100, capacity / 100)

    state = demo()
    policy = fit_policy(state.calibration.probabilities, assumptions)
    actions = decide(state.calibration.probabilities, policy)
    result = outcomes(state.labels, actions, assumptions)
    everything = outcomes(state.labels, approve_all(state.labels), assumptions)

    with results:
        _result(policy, result, everything)


def _result(policy: Policy, result: dict[str, Any], everything: dict[str, Any]) -> None:
    st.subheader("Result on synthetic demo data", anchor=False)
    tiles(
        [
            ("Sent to review", f"{result['review_share']:.1%}", None),
            ("Declined", f"{result['decline_share']:.1%}", None),
            ("Fraud caught (expected)", f"{result['fraud_caught']:.1%}", None),
            ("Legitimate applicants declined", f"{result['legitimate_declined']:.2%}", None),
        ]
    )
    scale = 1000 / result["rows"]
    totals = [
        (name, row["simulated_cost"]["total"] * scale, kind)
        for name, row, kind in (
            ("This policy", result, "main"),
            ("Approve everything", everything, ""),
        )
    ]
    st.markdown("**Simulated cost per 1,000 applications**")
    st.html(design.bars([(name, cost, million(cost), kind) for name, cost, kind in totals]))
    st.dataframe(
        {
            "Simulated cost per 1,000 applications": list(COSTS.values()),
            "This policy": [million(result["simulated_cost"][key] * scale) for key in COSTS],
            "Approve everything": [
                million(everything["simulated_cost"][key] * scale) for key in COSTS
            ],
        },
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"{SIMULATED} Review from a fraud probability of {policy.review_from:.1%}; decline from "
        f"{policy.decline_from:.1%}. Changing an input only moves these thresholds; no model is "
        "retrained."
    )


def _benchmark() -> None:
    design.source_note("final", FINAL_LABEL, key="benchmark")
    result = final()
    policies = result["policies"]
    top = result["simple_baselines"]["review_top_share"]
    headline = policies["headline"]
    st.write(
        "Fourteen policies were frozen before months 6-7 were opened. Each scenario changes one "
        "assumption from the headline."
    )
    order = ["headline", *(name for name in policies if name != "headline")]
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Assumptions": scenario_label(name),
                    "Sent to review": policies[name]["review_share"],
                    "Capacity": policies[name]["review_capacity"],
                    "Declined": policies[name]["decline_share"],
                    "Fraud caught": policies[name]["fraud_caught"],
                    "Cost": policies[name]["simulated_cost_per_1000"] / 1e6,
                    "Approve all": policies[name]["simulated_cost_approve_all_per_1000"] / 1e6,
                }
                for name in order
            ]
        ).style.format(
            {
                "Sent to review": "{:.1%}",
                "Capacity": "{:.0%}",
                "Declined": "{:.2%}",
                "Fraud caught": "{:.1%}",
                "Cost": "{:.1f}",
                "Approve all": "{:.1f}",
            }
        ),
        hide_index=True,
        width="stretch",
        height="content",
    )
    st.caption(
        f"Costs are in millions of rupiah per 1,000 applications. {SIMULATED} Compare costs "
        "within a row, not between rows."
    )
    st.markdown(
        "- **Every policy went over its review capacity.** Thresholds were set on month 5; the "
        "fraud rate was higher in months 6-7.\n"
        "- **A simple rule comes close.** Reviewing the 5% of applications with the highest "
        f"scores catches {top['fraud_caught']:.1%} of fraud at a simulated cost of "
        f"{million(top['simulated_cost_per_1000'])} per 1,000. The headline policy catches "
        f"{headline['fraud_caught']:.1%} at {million(headline['simulated_cost_per_1000'])}, "
        "partly because it reviewed more applications."
    )


def render() -> None:
    design.header(
        "Strategy simulator",
        "Business impact",
        "What would a policy cost? Change the assumptions on synthetic data, or compare the "
        "fourteen policies that were tested on the benchmark.",
    )
    simulator, benchmark = st.tabs(["Try your own assumptions", "Frozen policies, benchmark"])
    with simulator:
        _simulator()
    with benchmark:
        _benchmark()
