from __future__ import annotations

import design
import pandas as pd
import streamlit as st
from shared import (
    ACTION_NAMES,
    DEMO_LABEL,
    demo,
    feature_label,
    feature_value,
    project,
    scenario_label,
    tiles,
)

from fraudguard.decision.policy import decide
from views.reasons import show_decision

SHOWN = ("name_email_similarity", "foreign_request", "email_is_free", "device_os")
FLAGS = ("foreign_request", "email_is_free", "phone_home_valid", "keep_alive_session")


def _queue() -> None:
    state = demo()
    scenario = st.selectbox(
        "Policy", list(state.package.policies), format_func=scenario_label, key="screening_policy"
    )
    policy = state.package.policies[scenario]
    probabilities = state.package.probabilities(state.queue)
    actions = decide(probabilities, policy)
    tiles(
        [
            (f"{design.ACTION_MARKS[i]} {name}", f"{(actions == i).sum()}", None)
            for i, name in enumerate(ACTION_NAMES)
        ],
        below=[f"{(actions == i).mean():.1%} of the queue" for i in range(len(ACTION_NAMES))],
    )
    st.caption(
        f"{len(actions)} applications. Review from a fraud probability of "
        f"{policy.review_from:.1%}; decline from {policy.decline_from:.1%}."
    )
    table = pd.DataFrame(
        {
            "Application": state.queue["application"],
            "Fraud probability": probabilities.values * 100,
            "Action": [ACTION_NAMES[action] for action in actions],
        }
        | {
            feature_label(name): [feature_value(name, value) for value in state.queue[name]]
            for name in SHOWN
        }
    )
    wanted = st.pills(
        "Show", ACTION_NAMES, selection_mode="multi", default=["Review", "Decline"], key="shown"
    )
    table = table[table["Action"].isin(wanted)].sort_values("Fraud probability", ascending=False)
    if table.empty:
        st.write("No application matches this selection.")
        return
    marks = dict(zip(ACTION_NAMES, design.ACTION_MARKS, strict=True))
    colours = dict(zip(ACTION_NAMES, design.ACTION_COLOURS, strict=True))
    st.dataframe(
        table.style.format({"Action": lambda action: f"{marks[action]} {action}"}).map(
            lambda action: f"color: {colours[action]}", subset=["Action"]
        ),
        hide_index=True,
        width="stretch",
        column_config={
            "Fraud probability": st.column_config.ProgressColumn(
                format="%.1f%%", min_value=0, max_value=100
            )
        },
    )
    st.caption(
        "An action is a recommendation, not a finding of fraud. The Investigation page explains "
        "the score of each application."
    )


def _single() -> None:
    state, specs = demo(), project().features
    st.write("Change a few details and see how the score and the recommendation react.")
    application = state.queue.iloc[[0]].copy()
    left, right = st.columns(2)
    with left:
        application["name_email_similarity"] = st.slider(
            feature_label("name_email_similarity"), 0.0, 1.0, 0.5, 0.05
        )
        application["session_length_in_minutes"] = float(
            st.slider(feature_label("session_length_in_minutes"), 0, 107, 40)
        )
        low, high = (int(bound) for bound in specs.get("velocity_24h").range)
        application["velocity_24h"] = float(
            st.slider(feature_label("velocity_24h"), low, high, (low + high) // 2)
        )
    with right:
        for name in ("payment_type", "device_os"):
            application[name] = st.selectbox(feature_label(name), specs.get(name).categories)
        for name in FLAGS:
            application[name] = int(st.toggle(feature_label(name), value=False))
    show_decision(application, key="single", name="Your test application")


def render() -> None:
    design.header(
        "Application board",
        "Fraud screening",
        "See which applications the policy would send to a person, and how a score reacts to the "
        "details of an application.",
        "demo",
        DEMO_LABEL,
    )
    queue, single = st.tabs(["Application queue", "Score one application"])
    with queue:
        _queue()
    with single:
        _single()
