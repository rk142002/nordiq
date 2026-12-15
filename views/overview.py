import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine import analytics, data_loader, schema, validation
from ui import state, theme

df, meta, checks = state.dataset()
theme.page_header("01 · Overview", "Nordic deal universe",
                  "Coverage, composition and data integrity of the loaded transaction set.", meta)

h = analytics.headline(df)
yrs = f"{h['years'][0]}–{h['years'][1]}" if h["years"] else "–"
theme.kpi_row([
    ("Transactions", f"{h['deals']:,}", f"announced {yrs}"),
    ("Acquirers", f"{h['acquirers']:,}", "ultimate parents"),
    ("Markets", str(df["acquirer_country"].nunique()), "FI · SE · NO · DK"),
    ("Median deal value", theme.eur(h["median_value"]), f"total {theme.eur(h['total_value'], 0)}"),
    ("Cross-border", theme.pct(h["cross_border_share"], 0), "of deals"),
    ("Median RPR", theme.num(h["median_rpr"], 3), "price / 52-week high"),
])

# ------------------------------------------------------------------ activity
theme.section("Deal activity")
c1, c2 = st.columns([3, 2])
with c1:
    by_year = df.groupby("year").size().reindex(range(int(df["year"].min()), int(df["year"].max()) + 1),
                                                fill_value=0)
    fig = go.Figure(go.Bar(x=by_year.index, y=by_year.values, marker_color=theme.S1,
                           marker_line_width=0,
                           hovertemplate="%{x}: %{y} deals<extra></extra>"))
    fig.update_layout(title="Announced deals per year", yaxis_title="Deals", xaxis=dict(dtick=2))
    theme.plot(fig, 300)
with c2:
    by_c = (df["acquirer_country"].map(schema.COUNTRIES).fillna(df["acquirer_country"])
            .value_counts().sort_values())
    fig = go.Figure(go.Bar(y=by_c.index, x=by_c.values, orientation="h", marker_color=theme.S1,
                           text=by_c.values, textposition="outside", cliponaxis=False,
                           textfont=dict(color=theme.TEXT_2),
                           hovertemplate="%{y}: %{x} deals<extra></extra>"))
    fig.update_layout(title="Deals by acquirer country", xaxis=dict(showgrid=False, showticklabels=False),
                      yaxis=dict(showgrid=False))
    theme.plot(fig, 300)

c3, c4 = st.columns([3, 2])
with c3:
    by_s = df["sector"].value_counts().sort_values()
    fig = go.Figure(go.Bar(y=by_s.index, x=by_s.values, orientation="h", marker_color=theme.S1,
                           text=by_s.values, textposition="outside", cliponaxis=False,
                           textfont=dict(color=theme.TEXT_2),
                           hovertemplate="%{y}: %{x} deals<extra></extra>"))
    fig.update_layout(title="Deals by acquirer sector (TRBC economic sector)",
                      xaxis=dict(showgrid=False, showticklabels=False), yaxis=dict(showgrid=False))
    theme.plot(fig, 300)
with c4:
    mix = pd.crosstab(df["target_status"], df["payment"]).reindex(
        index=[s for s in schema.TARGET_STATUSES if s in set(df["target_status"])],
        columns=[p for p in schema.PAYMENTS if p in set(df["payment"])], fill_value=0)
    rows = "".join(
        f"<tr><td>{html.escape(str(i))}</td>"
        + "".join(f'<td class="num">{v}</td>' for v in r)
        + f'<td class="num"><b>{r.sum()}</b></td></tr>'
        for i, r in mix.iterrows())
    head = "".join(f"<th style='text-align:right'>{html.escape(c)}</th>" for c in mix.columns)
    st.markdown("<div style='font-size:13px;color:#e8eaed;margin:6px 0 10px 2px'>"
                "Target status × payment</div>"
                f"<table class='nq-table'><tr><th>Target</th>{head}<th style='text-align:right'>Total</th></tr>"
                f"{rows}</table>", unsafe_allow_html=True)
    theme.note("Counts of deals. Payment is classified from the consideration field; "
               "‘Other/unknown’ covers undisclosed or non-standard consideration.")

# ------------------------------------------------------------------ funnel
theme.section("Research sample construction")
funnel = data_loader.load_funnel()
steps = pd.DataFrame(funnel["steps"])
c5, c6 = st.columns([3, 2])
with c5:
    labels = steps["step"][::-1]
    vals = steps["deals"][::-1]
    fig = go.Figure(go.Bar(y=labels, x=vals, orientation="h", marker_color=theme.S1,
                           text=[f"{v:,}" for v in vals], textposition="outside", cliponaxis=False,
                           textfont=dict(color=theme.TEXT_2),
                           hovertemplate="%{y}<br>%{x:,} deals<extra></extra>"))
    fig.update_layout(title=funnel["title"], xaxis=dict(type="log", showgrid=False, showticklabels=False),
                      yaxis=dict(showgrid=False, tickfont=dict(size=11)), margin=dict(l=10, r=60, t=44, b=10))
    theme.plot(fig, 470)
with c6:
    theme.note(
        "<b style='color:#e8eaed'>Where the data come from.</b><br>"
        "The funnel is the real screening path of the underlying thesis: LSEG Workspace deal records "
        "for Finnish, Swedish, Norwegian and Danish listed acquirers, narrowed to completed control "
        "acquisitions with price, accounting and benchmark data. Bars use a log scale so every step "
        "stays visible.<br><br>"
        "Only aggregate counts are shown. Licensed deal-level data are never stored in this "
        "repository; the public demo runs on a synthetic dataset with the same structure.<br><br>"
        "<b style='color:#e8eaed'>Key variables</b><br>"
        "<b>RPR</b>: acquirer share price six trading days before announcement divided by its "
        "52-week high (Ma, Whidbee &amp; Zhang, 2019).<br>"
        "<b>IA-OROA</b>: EBITDA / lagged total assets minus the TRBC industry median, over "
        "fiscal years −3…−1 (pre) and +1…+3 (post).<br>"
        "<b>PM abnormal OROA</b>: post-deal IA-OROA minus that of performance-matched peers.<br>"
        "<b>CAR[−5,+1]</b>: cumulative abnormal stock return from five days before to one day after the announcement.")

# ------------------------------------------------------------------ integrity
theme.section("Data integrity")
status = validation.summary(checks)
rows = "".join(f"<tr><td>{theme.chip(c.status)}</td><td>{html.escape(c.name)}</td>"
               f"<td style='color:{theme.TEXT_2}'>{html.escape(c.detail)}</td></tr>" for c in checks)
st.markdown(f"<table class='nq-table'><tr><th>Status</th><th>Check</th><th>Result</th></tr>{rows}</table>",
            unsafe_allow_html=True)
if status == "FAIL":
    st.error("At least one integrity check failed. Fix the data before relying on any figure.")
if not meta.synthetic and meta.missing:
    theme.note("Columns not found in the private file (edit config/column_map_thesis.json): "
               + ", ".join(meta.missing))
