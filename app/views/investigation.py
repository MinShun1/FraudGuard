from __future__ import annotations

import design
import numpy as np
import streamlit as st
from shared import ACTION_NAMES, DEMO_LABEL, demo, feature_label, feature_value

from fraudguard.decision.policy import decide
from views.reasons import show_decision

GROUPS = {
    "Identity and contact": (
        "name_email_similarity",
        "email_is_free",
        "phone_home_valid",
        "phone_mobile_valid",
        "date_of_birth_distinct_emails_4w",
        "customer_age",
        "current_address_months_count",
        "prev_address_months_count",
    ),
    "Application": (
        "payment_type",
        "source",
        "foreign_request",
        "days_since_request",
        "intended_balcon_amount",
        "proposed_credit_limit",
        "zip_count_4w",
        "bank_branch_count_8w",
    ),
    "Finances": (
        "income",
        "employment_status",
        "housing_status",
        "credit_risk_score",
        "bank_months_count",
        "has_other_cards",
    ),
}
OTHER = "Device and activity"  # every remaining feature


def render() -> None:
    design.header(
        "Investigation dossier",
        "Investigation",
        "Pick an application to see its score, the recommended action and the reasons.",
        "demo",
        DEMO_LABEL,
    )
    state = demo()
    probabilities = state.package.probabilities(state.queue)
    actions = decide(probabilities, state.package.headline)
    order = np.argsort(-probabilities.values, kind="stable")
    names = state.queue["application"].to_numpy()
    labels = {
        names[i]: f"{names[i]}: {probabilities.values[i]:.1%}, {ACTION_NAMES[actions[i]].lower()}"
        for i in order
    }
    chosen = st.selectbox(
        "Application, highest risk first",
        list(labels),
        format_func=labels.__getitem__,
        width=560,
    )
    application = state.queue[state.queue["application"] == chosen]
    show_decision(application, key="investigation", name=chosen)

    columns = state.package.pipeline.columns
    missing = state.package.pipeline.features(application).iloc[0].isna()
    values = {
        name: "Missing" if missing[name] else feature_value(name, application.iloc[0][name])
        for name in columns
    }
    grouped = {name for group in GROUPS.values() for name in group}
    groups = {title: [n for n in group if n in values] for title, group in GROUPS.items()}
    groups[OTHER] = [name for name in columns if name not in grouped]
    st.space("small")
    with st.container(key="paper_details"):
        st.subheader("All details of this application", anchor=False)
        st.html(
            design.details(
                {
                    title: [(feature_label(name), values[name]) for name in group]
                    for title, group in groups.items()
                }
            )
        )
    with st.expander("Show all details as a table"):
        st.dataframe(
            {
                "Feature": [feature_label(name) for name in columns],
                "Value": [values[name] for name in columns],
            },
            hide_index=True,
            width="stretch",
        )
