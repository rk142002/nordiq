"""Visual system: colours, CSS, Plotly template and small HTML components."""
from __future__ import annotations

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# Surfaces and ink (dark, institutional).
PAGE = "#0f1115"
SURFACE = "#14171c"
RAISED = "#1a1e24"
BORDER = "rgba(255,255,255,0.08)"
TEXT = "#e8eaed"
TEXT_2 = "#9c9c9c"
GRID = "#262a31"
AXIS = "#474747"
FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
MONO = 'ui-monospace, "SFMono-Regular", "Cascadia Mono", Consolas, monospace'

# Categorical slots (validated on SURFACE, dark mode, all pairs) - fixed order.
S1, S2, S3 = "#338ced", "#e76624", "#00a888"
SERIES = [S1, S2, S3]
# Diverging (below / above hurdle) with a neutral grey midpoint.
DIV_LOW, DIV_MID, DIV_HIGH = "#eb6263", "#383838", "#338ced"
# Status (never used for series).
GOOD, WARN, CRIT = "#0aac23", "#fbb315", "#dc3c3d"

CSS = f"""
<style>
:root {{ --nq-border: {BORDER}; }}
html, body, [class*="css"] {{ font-family: {FONT}; }}
.block-container {{ padding-top: 4.2rem; padding-bottom: 3rem; max-width: 1480px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
[data-testid="stSidebar"] {{ border-right: 1px solid var(--nq-border); }}
.nq-brand {{ font-weight: 700; letter-spacing: 0.18em; font-size: 1.05rem; color: {TEXT}; }}
.nq-brand-sub {{ font-size: 0.68rem; letter-spacing: 0.16em; color: {TEXT_2}; text-transform: uppercase; margin-top: 2px; }}
.nq-head {{ display:flex; align-items:flex-end; justify-content:space-between; gap:1rem;
            border-bottom: 1px solid var(--nq-border); padding-bottom: .7rem; margin-bottom: 1.1rem; }}
.nq-eyebrow {{ font-size: .68rem; letter-spacing: .16em; text-transform: uppercase; color: {TEXT_2}; }}
.nq-title {{ font-size: 1.55rem; font-weight: 650; color: {TEXT}; line-height: 1.2; margin-top: .15rem; }}
.nq-sub {{ font-size: .88rem; color: {TEXT_2}; margin-top: .25rem; }}
.nq-badge {{ font-size: .68rem; letter-spacing: .08em; text-transform: uppercase; padding: .28rem .6rem;
             border-radius: 4px; border: 1px solid var(--nq-border); color: {TEXT_2}; white-space: nowrap; }}
.nq-badge.demo {{ color: {WARN}; border-color: rgba(251,179,21,.35); }}
.nq-badge.private {{ color: {GOOD}; border-color: rgba(10,172,35,.35); }}
.nq-kpi {{ background: {SURFACE}; border: 1px solid var(--nq-border); border-radius: 6px; padding: .75rem .9rem; height: 100%; }}
.nq-kpi-label {{ font-size: .66rem; letter-spacing: .12em; text-transform: uppercase; color: {TEXT_2}; }}
.nq-kpi-value {{ font-size: 1.45rem; font-weight: 650; color: {TEXT}; margin-top: .2rem; line-height: 1.15; }}
.nq-kpi-sub {{ font-size: .74rem; color: {TEXT_2}; margin-top: .15rem; }}
.nq-section {{ font-size: .7rem; letter-spacing: .16em; text-transform: uppercase; color: {TEXT_2};
               margin: 1.2rem 0 .5rem 0; }}
.nq-note {{ font-size: .78rem; color: {TEXT_2}; line-height: 1.45; }}
.nq-banner {{ border: 1px solid rgba(251,179,21,.30); background: rgba(251,179,21,.06); color: {TEXT};
              border-radius: 6px; padding: .55rem .8rem; font-size: .82rem; margin-bottom: 1rem; }}
.nq-banner b {{ color: {WARN}; }}
.nq-chip {{ display:inline-block; font-size:.68rem; font-weight:600; letter-spacing:.06em; padding:.1rem .45rem; border-radius:3px; }}
.nq-chip.PASS {{ color:{GOOD}; background: rgba(10,172,35,.10); }}
.nq-chip.WARN {{ color:{WARN}; background: rgba(251,179,21,.10); }}
.nq-chip.FAIL {{ color:{CRIT}; background: rgba(220,60,61,.12); }}
.nq-table {{ width:100%; border-collapse: collapse; font-size: .82rem; }}
.nq-table td, .nq-table th {{ padding: .38rem .5rem; border-bottom: 1px solid var(--nq-border); text-align:left; }}
.nq-table th {{ color: {TEXT_2}; font-weight: 500; font-size: .7rem; letter-spacing: .08em; text-transform: uppercase; }}
.nq-table td.num {{ text-align:right; font-variant-numeric: tabular-nums; font-family: {MONO}; }}
[data-testid="stMetricValue"] {{ font-variant-numeric: tabular-nums; }}
footer {{ visibility: hidden; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def _register_template() -> None:
    axis = dict(gridcolor=GRID, linecolor=AXIS, tickcolor=AXIS, zeroline=False, automargin=True,
                title=dict(font=dict(color=TEXT_2, size=11)), tickfont=dict(color=TEXT_2, size=11))
    pio.templates["nordiq"] = go.layout.Template(layout=dict(
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, color=TEXT_2, size=12),
        colorway=SERIES,
        title=dict(font=dict(color=TEXT, size=13), x=0, xanchor="left", y=0.97),
        xaxis={**axis, "showgrid": False}, yaxis={**axis, "showgrid": True},
        margin=dict(l=10, r=14, t=44, b=10),
        hoverlabel=dict(bgcolor=RAISED, bordercolor=AXIS, font=dict(color=TEXT, family=FONT)),
        legend=dict(orientation="h", y=1.0, x=1, xanchor="right", yanchor="bottom",
                    font=dict(color=TEXT_2, size=11), bgcolor="rgba(0,0,0,0)"),
        bargap=0.28,
    ))
    pio.templates.default = "nordiq"


_register_template()


def page_header(eyebrow: str, title: str, subtitle: str, meta, uses_data: bool = True) -> None:
    if not uses_data:
        badge = '<span class="nq-badge">Deterministic model</span>'
    elif meta.synthetic:
        badge = '<span class="nq-badge demo">Synthetic demo data</span>'
    else:
        badge = '<span class="nq-badge private">Private dataset · local only</span>'
    st.markdown(
        f'<div class="nq-head"><div><div class="nq-eyebrow">{html.escape(eyebrow)}</div>'
        f'<div class="nq-title">{html.escape(title)}</div>'
        f'<div class="nq-sub">{html.escape(subtitle)}</div></div>{badge}</div>',
        unsafe_allow_html=True)
    if meta.synthetic and uses_data:
        st.markdown(
            '<div class="nq-banner"><b>Demo mode.</b> Deal-level records are synthetic and '
            'company names are invented. Charts show how the tool works, not research findings.</div>',
            unsafe_allow_html=True)


def kpi_row(items: list[tuple[str, str, str]]) -> None:
    cols = st.columns(len(items))
    for col, (label, value, sub) in zip(cols, items):
        col.markdown(
            f'<div class="nq-kpi"><div class="nq-kpi-label">{html.escape(label)}</div>'
            f'<div class="nq-kpi-value">{html.escape(value)}</div>'
            f'<div class="nq-kpi-sub">{html.escape(sub)}</div></div>',
            unsafe_allow_html=True)


def section(label: str) -> None:
    st.markdown(f'<div class="nq-section">{html.escape(label)}</div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="nq-note">{text}</div>', unsafe_allow_html=True)


def chip(status: str) -> str:
    return f'<span class="nq-chip {status}">{status}</span>'


# ----------------------------------------------------------------- formatting
def pct(x, d: int = 1) -> str:
    return "–" if x is None or x != x else f"{x * 100:.{d}f}%"


def eur(x, d: int = 1) -> str:
    if x is None or x != x:
        return "–"
    sign = "−" if x < 0 else ""
    x = abs(x)
    if x >= 1000:
        return f"{sign}€{x / 1000:,.{d}f}bn"
    return f"{sign}€{x:,.{d}f}m"


def num(x, d: int = 2) -> str:
    return "–" if x is None or x != x else f"{x:,.{d}f}"


def ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def mult(x, d: int = 2) -> str:
    return "–" if x is None or x != x else f"{x:.{d}f}x"


def plot(fig: go.Figure, height: int = 320) -> None:
    fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False,
                    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]})
