"""FraudGuard's application. Run from the repository root:

uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import design
import streamlit as st
from views import (
    business_impact,
    executive_overview,
    fraud_screening,
    investigation,
    model_performance,
    monitoring,
)

st.set_page_config(
    page_title="FraudGuard", page_icon=str(design.STATIC / "logo_mark.svg"), layout="wide"
)
# The icon of each page is app/static/icons/<url_path>.svg.
page = st.navigation(
    [
        st.Page(executive_overview.render, title="Overview", url_path="overview", default=True),
        st.Page(fraud_screening.render, title="Screening", url_path="screening"),
        st.Page(investigation.render, title="Investigation", url_path="investigation"),
        st.Page(model_performance.render, title="Performance", url_path="performance"),
        st.Page(business_impact.render, title="Simulator", url_path="impact"),
        st.Page(monitoring.render, title="Monitoring", url_path="monitoring"),
    ],
    position="top",
)
design.apply()
page.run()
st.caption(
    "Portfolio project on the public BAF benchmark (CC BY-NC-ND 4.0). "
    "Not for real credit or fraud decisions."
)
