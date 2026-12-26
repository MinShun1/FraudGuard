"""The Operation Room look: colours, original assets and the HTML blocks that pages share.

Presentation only. Every number shown by these blocks is passed in by a page.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from html import escape
from pathlib import Path
from typing import Any
from urllib.parse import quote

import altair as alt
import streamlit as st

STATIC = Path(__file__).parent / "static"
INK, PAPER = "#1C1A18", "#F0E8D8"
# Chart colours, checked for contrast and for colour-blind readers on each background.
ON_BLACK = {"main": "#D93A46", "second": "#BD934B", "muted": "#A79F92"}
ON_PAPER = {"raises": "#B51E2B", "lowers": "#292929"}
ACTION_MARKS = ("○", "◐", "●")  # approve, review, decline
ACTION_COLOURS = ("#A79F92", "#D3AC68", "#EC6A72")
STAMPS = ("Approve recommended", "Under review", "Decline recommended")
# The three kinds of numbers in the app, and the one kind of analysis that looks like monitoring.
SOURCES = {
    "final": ("Final test result", "Months 6-7, run once"),
    "development": ("Development estimate", "Month 5"),
    "demo": ("Synthetic demo", "Made-up data"),
    "historical": ("Historical analysis", "Not live monitoring"),
}
GRAIN = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="220" height="160"><filter id="g" x="0" y="0" '
    'width="1" height="1"><feTurbulence type="fractalNoise" baseFrequency=".5" numOctaves="2" '
    'seed="9"/><feColorMatrix type="matrix" values="0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  '
    '0 0 0 -7 5.15"/></filter><rect width="220" height="160" filter="url(#g)"/></svg>'
)


ROUTE = (  # one incoming line that splits towards the three decisions
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 300" preserveAspectRatio="none" '
    'fill="none" stroke="#C49A52" stroke-width="2" stroke-dasharray="7 6"><g><path '
    'vector-effect="non-scaling-stroke" d="M4 150H116M54 150V50H116M54 150V250H116"/></g></svg>'
)


def _data_uri(svg: str) -> str:
    return f'url("data:image/svg+xml,{quote(svg)}")'


@st.cache_data
def _style(modified: float) -> str:
    """The stylesheet, with the module icons and the stamp texture written into it."""
    rules = [
        (STATIC / "style.css").read_text("utf-8"),
        f":root{{--grain:{_data_uri(GRAIN)};--route:{_data_uri(ROUTE)}}}",
    ]
    for icon in sorted((STATIC / "icons").glob("*.svg")):
        # The default page's link has no path of its own.
        ends = [f'[href$="/{icon.stem}"]'] + (['[href$="/"]'] if icon.stem == "overview" else [])
        links = ",".join(
            f'a[data-testid="{kind}"]{end}::before'
            for kind in ("stTopNavLink", "stTopNavDropdownLink", "stSidebarNavLink")
            for end in ends
        )
        rules.append(f"{links}{{--icon:{_data_uri(icon.read_text('utf-8').strip())}}}")
    return "\n".join(rules)


def apply() -> None:
    """Logo and stylesheet; called once per run, before the page."""
    st.logo(str(STATIC / "logo.svg"), size="large")
    st.html(f"<style>{_style((STATIC / 'style.css').stat().st_mtime)}</style>")


def stamp(text: str, small: str = "", kind: str = "") -> str:
    below = f"<small>{escape(small)}</small>" if small else ""
    return f'<div class="fg-stamp {kind}"><b>{escape(text)}</b>{below}</div>'


def header(kicker: str, title: str, introduction: str, source: str = "", label: str = "") -> None:
    """Page title and, when the whole page has one source, the stamp that names it."""
    with st.container(key="header"):
        left, right = st.columns([1.75, 1], gap="large", vertical_alignment="bottom")
        with left:
            st.html(f'<div class="fg-kicker">{escape(kicker)}</div>')
            st.title(title, anchor=False)
            st.write(introduction)
        if source:
            with right:
                source_note(source, label, key="page")


def source_note(source: str, label: str, *, key: str) -> None:
    """Where the numbers come from: a stamp and its explanation, always together."""
    with st.container(key=f"source_{source}_{key}"):
        st.html(stamp(*SOURCES[source], kind=source))
        (st.warning if source == "demo" else st.info)(label)


@contextmanager
def case_file(key: str, name: str) -> Iterator[None]:
    """A paper folder with a labelled tab."""
    st.html(f'<div class="fg-tab"><span>Case file</span><b>{escape(name)}</b></div>')
    with st.container(key=f"paper_{key}"):
        yield


def threshold_scale(probability: float, review_from: float, decline_from: float) -> str:
    """Where one probability falls between the policy's two thresholds."""
    left, middle = review_from * 100, (decline_from - review_from) * 100
    steps = (
        ("approve", "Approve", f"below {review_from:.1%}"),
        ("review", "Review", f"from {review_from:.1%}"),
        ("decline", "Decline", f"from {decline_from:.1%}"),
    )
    return (
        f'<div class="fg-scale" role="img" aria-label="Fraud probability {probability:.1%}. '
        f'Review from {review_from:.1%}, decline from {decline_from:.1%}.">'
        f'<div class="bar"><i class="approve" style="width:{left:.2f}%"></i>'
        f'<i class="review" style="width:{middle:.2f}%"></i><i class="decline"></i>'
        f'<em style="left:{probability * 100:.2f}%"></em></div></div>' + keys(steps)
    )


def keys(rows: Iterable[tuple[str, str, str]]) -> str:
    """A legend: style, name and an optional remark. It wraps on a narrow screen."""
    items = (
        f'<li><i class="{kind}"></i><b>{escape(name)}</b> {escape(text)}</li>'
        for kind, name, text in rows
    )
    return f'<ul class="fg-keys">{"".join(items)}</ul>'


def dots(title: str, summary: str, hit: int, kind: str) -> str:
    """One hundred markers, ``hit`` of them filled."""
    marks = "".join(f'<i class="{kind if i < hit else ""}"></i>' for i in range(100))
    return (
        f'<div class="fg-dots"><p><b>{escape(title)}</b><span>{escape(summary)}</span></p>'
        f'<div role="img" aria-label="{escape(title)}: {escape(summary)}">{marks}</div></div>'
    )


def bars(rows: list[tuple[str, float, str, str]]) -> str:
    """Horizontal bars from zero: label, size, value as text and style."""
    longest = max(size for _, size, _, _ in rows) or 1
    return '<div class="fg-bars">' + "".join(
        f'<div><span>{escape(label)}</span><b>{escape(text)}</b>'
        f'<i class="{kind}" style="width:{size / longest * 100:.1f}%"></i></div>'
        for label, size, text, kind in rows
    ) + "</div>"  # fmt: skip


def lanes(rows: list[tuple[str, str, str, str, str]]) -> str:
    """The three decisions as one route that splits: name, share, interval, meaning, detail."""
    return '<div class="fg-lanes"><div>' + "".join(
        f'<section><b class="name">{escape(name)}</b><b class="share">{escape(share)}<small>{escape(interval)}</small></b>'
        f'<p>{escape(meaning)}<small>{escape(detail)}</small></p></section>'
        for name, share, interval, meaning, detail in rows
    ) + "</div></div>"  # fmt: skip


def details(groups: dict[str, list[tuple[str, str]]]) -> str:
    """Label and value pairs, in named groups."""
    return '<div class="fg-details">' + "".join(
        f"<section><h4>{escape(group)}</h4><dl>"
        + "".join(f"<div><dt>{escape(k)}</dt><dd>{escape(v)}</dd></div>" for k, v in pairs)
        + "</dl></section>"
        for group, pairs in groups.items()
    ) + "</div>"  # fmt: skip


def terms(meanings: dict[str, str]) -> str:
    """Terms and their plain-language meaning."""
    return '<dl class="fg-terms">' + "".join(
        f"<div><dt>{escape(term)}</dt><dd>{escape(text)}</dd></div>"
        for term, text in meanings.items()
    ) + "</dl>"  # fmt: skip


def paper_chart(chart: Any) -> Any:
    """Dark text for a chart that sits on paper."""
    return chart.properties(background="transparent").configure_axis(
        labelColor=INK, titleColor=INK, domainColor=INK, tickColor=INK, gridColor="#D8CCB4"
    )


def ranked_bars(
    frame: Any, value: str, title: str, form: str, *, limit: float | None = None
) -> alt.LayerChart:
    """One bar per ``Feature``, in the given order, with an optional reference line."""
    chart = (
        alt.Chart(frame)
        .mark_bar(size=14, color=ON_BLACK["main"])
        .encode(
            x=alt.X(
                f"{value}:Q",
                title=title,
                axis=alt.Axis(format=form, tickCount=5),
                # Room for the figure at the end of the longest bar.
                scale=alt.Scale(domain=[0, float(frame[value].max()) * 1.3], nice=False),
            ),
            y=alt.Y(
                "Feature:N",
                sort=None,
                title=None,
                axis=alt.Axis(labelExpr="split(datum.label, ', ')", labelLimit=280),
            ),
            tooltip=["Feature", alt.Tooltip(f"{value}:Q", title=title, format=form)],
        )
    )
    layers = end_labels(chart, value, form, PAPER)
    if limit is not None:
        rule = alt.Chart(alt.Data(values=[{value: limit}])).mark_rule(
            strokeDash=[4, 4], strokeWidth=1.5, color=PAPER
        )
        layers = rule.encode(x=f"{value}:Q") + layers
    return layers.properties(height=36 * len(frame) + 50)


def end_labels(chart: alt.Chart, value: str, form: str, colour: str) -> alt.LayerChart:
    """Bars plus their value, written past the end of each bar."""
    text = {"baseline": "middle", "fontSize": 13, "color": colour}
    encoding = {"text": alt.Text(f"{value}:Q", format=form), "color": alt.value(colour)}
    positive = chart.transform_filter(f"datum['{value}'] >= 0").mark_text(
        align="left", dx=6, **text
    )
    negative = chart.transform_filter(f"datum['{value}'] < 0").mark_text(align="right", dx=-6, **text)  # fmt: skip
    return alt.layer(chart, positive.encode(**encoding), negative.encode(**encoding))
