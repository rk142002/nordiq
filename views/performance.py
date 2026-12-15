import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine import analytics, schema
from ui import state, theme

df, meta, _ = state.dataset()
theme.page_header("03 · Performance", "Post-acquisition operating performance",
                  "Is the acquirer's 52-week-high ratio (RPR) before the announcement related to what "
                  "happens to its profitability after the deal?", meta)

with st.container(border=True):
    a, b, c = st.columns([2, 1.4, 1.6])
    outcome = a.selectbox("Outcome", list(schema.OUTCOMES), format_func=schema.OUTCOMES.get, index=1)
    split_opts = {"None": None, "Domestic vs cross-border": "geo", "Target status": "target_status"}
    split_label = b.selectbox("Split by", list(split_opts))
    sectors = c.multiselect("Sectors", sorted(df["sector"].dropna().unique()), placeholder="All sectors")

d = df if not sectors else df[df["sector"].isin(sectors)]
d = d.assign(geo=np.where(d["cross_border"] == True, "Cross-border", "Domestic"))  # noqa: E712
by = split_opts[split_label]
label = schema.OUTCOMES[outcome]

hml = analytics.high_minus_low(d, outcome)
n_obs = int(d[outcome].notna().sum())
theme.kpi_row([
    ("Observations", f"{n_obs:,}", f"{d.loc[d[outcome].notna(), 'cluster_id'].nunique():,} acquirers"),
    ("Mean outcome", theme.pct(d[outcome].mean(), 2), label),
    ("Q5 − Q1", theme.pct(hml["diff"], 2), "highest minus lowest RPR quintile"),
    ("Welch t", theme.num(hml["t"], 2), f"p = {theme.num(hml['p'], 3)}"),
])

# ------------------------------------------------------------------ quintiles
theme.section("Outcome by RPR quintile")
prof = analytics.quintile_profile(d, outcome, by=by)
c1, c2 = st.columns([3, 2])
with c1:
    fig = go.Figure()
    groups = [None] if by is None else [g for g in prof[by].dropna().unique()]
    if by == "target_status":
        groups = [g for g in schema.TARGET_STATUSES if g in groups]
    elif by == "geo":
        groups = [g for g in ["Domestic", "Cross-border"] if g in groups]
    offsets = np.linspace(-0.18, 0.18, len(groups)) if len(groups) > 1 else [0.0]
    for i, (g, off) in enumerate(zip(groups, offsets)):
        p = prof if g is None else prof[prof[by] == g]
        fig.add_trace(go.Scatter(
            x=p["rpr_quintile"].astype(float) + off, y=p["mean"] * 100, name=g or label,
            mode="markers+lines", line=dict(width=2, color=theme.SERIES[i % 3]),
            marker=dict(size=10, color=theme.SERIES[i % 3], line=dict(width=2, color=theme.SURFACE)),
            error_y=dict(type="data", symmetric=False, array=(p["ci_high"] - p["mean"]) * 100,
                         arrayminus=(p["mean"] - p["ci_low"]) * 100, thickness=1.5, width=0,
                         color=theme.SERIES[i % 3]),
            customdata=np.c_[p["n"], p["median"] * 100, p["mean_rpr"]],
            hovertemplate=("Quintile %{x:.0f}<br>Mean %{y:.2f}%<br>Median %{customdata[1]:.2f}%"
                           "<br>Mean RPR %{customdata[2]:.3f}<br>N = %{customdata[0]:.0f}<extra>"
                           + (g or "") + "</extra>")))
    fig.add_hline(y=0, line=dict(color=theme.AXIS, width=1))
    fig.update_layout(title=f"{label}: mean by RPR quintile, 95% CI", showlegend=by is not None,
                      xaxis=dict(tickmode="array", tickvals=[1, 2, 3, 4, 5],
                                 ticktext=["Q1<br>far below high", "Q2", "Q3", "Q4", "Q5<br>near high"]),
                      yaxis_title=f"{label} (%)")
    theme.plot(fig, 360)
with c2:
    t = prof.copy()
    show = ["rpr_quintile"] + ([by] if by else []) + ["n", "mean_rpr", "mean", "median", "ci_low", "ci_high"]
    t = t[show]
    for col in ["mean", "median", "ci_low", "ci_high"]:
        t[col] = t[col] * 100
    st.dataframe(t, hide_index=True, column_config={
        "rpr_quintile": st.column_config.NumberColumn("Quintile", format="Q%d"),
        "geo": "Geography", "target_status": "Target",
        "n": st.column_config.NumberColumn("N", format="%d"),
        "mean_rpr": st.column_config.NumberColumn("Mean RPR", format="%.3f"),
        "mean": st.column_config.NumberColumn("Mean %", format="%.2f"),
        "median": st.column_config.NumberColumn("Median %", format="%.2f"),
        "ci_low": st.column_config.NumberColumn("CI low %", format="%.2f"),
        "ci_high": st.column_config.NumberColumn("CI high %", format="%.2f"),
    })

# ------------------------------------------------------------------ scatter
theme.section("Deal-level view")
c3, c4 = st.columns(2)
with c3:
    s = d.dropna(subset=["rpr", outcome])
    fig = go.Figure(go.Scatter(
        x=s["rpr"], y=s[outcome] * 100, mode="markers", name="Deals",
        marker=dict(size=8, color=theme.S1, opacity=0.55, line=dict(width=1, color=theme.SURFACE)),
        customdata=np.c_[s["acquirer"], s["year"]],
        hovertemplate="%{customdata[0]} (%{customdata[1]})<br>RPR %{x:.3f}<br>%{y:.1f}%<extra></extra>"))
    if len(s) > 2:
        b1, b0 = np.polyfit(s["rpr"], s[outcome] * 100, 1)
        xs = np.linspace(s["rpr"].min(), s["rpr"].max(), 50)
        fig.add_trace(go.Scatter(x=xs, y=b0 + b1 * xs, mode="lines", name="OLS fit",
                                 line=dict(color=theme.S2, width=2), hoverinfo="skip"))
    fig.add_hline(y=0, line=dict(color=theme.AXIS, width=1))
    fig.update_layout(title=f"RPR vs {label}", xaxis_title="RPR (price / 52-week high)",
                      yaxis_title=f"{label} (%)")
    theme.plot(fig, 360)
with c4:
    s = d.dropna(subset=["ia_oroa_pre", "ia_oroa_post"])
    lim = float(np.nanpercentile(np.abs(np.r_[s["ia_oroa_pre"], s["ia_oroa_post"]]), 99)) * 100
    fig = go.Figure(go.Scatter(
        x=s["ia_oroa_pre"] * 100, y=s["ia_oroa_post"] * 100, mode="markers", name="Deals",
        marker=dict(size=8, color=theme.S1, opacity=0.55, line=dict(width=1, color=theme.SURFACE)),
        customdata=np.c_[s["acquirer"], s["year"]],
        hovertemplate="%{customdata[0]} (%{customdata[1]})<br>pre %{x:.1f}% → post %{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=[-lim, lim], y=[-lim, lim], mode="lines", name="No change",
                             line=dict(color=theme.TEXT_2, width=1, dash="dot"), hoverinfo="skip"))
    fig.update_layout(title="Pre- vs post-deal industry-adjusted OROA",
                      xaxis=dict(title="Pre IA-OROA, years −3…−1 (%)", range=[-lim, lim]),
                      yaxis=dict(title="Post IA-OROA, years +1…+3 (%)", range=[-lim, lim]))
    theme.plot(fig, 360)
theme.note("Points above the dotted line improved relative to their industry after the deal. "
           "Mean reversion pulls extreme pre-deal values toward zero, which is why the thesis "
           "controls for pre-deal performance and uses performance-matched benchmarks.")

# ------------------------------------------------------------------ regression
theme.section("Regression builder")
with st.container(border=True):
    a, b = st.columns([3, 1])
    controls = a.multiselect("Controls (RPR is always included)", list(schema.CONTROLS),
                             default=["ia_oroa_pre", "ln_mcap", "leverage", "rel_size"],
                             format_func=schema.CONTROLS.get)
    year_fe = b.checkbox("Year fixed effects", value=True)
    b.caption("SEs clustered by acquirer (ultimate parent).")
try:
    res = analytics.regress(d, outcome, ["rpr"] + controls, year_fe=year_fe)
    t = res.table.copy()
    t["Sig."] = t["p"].map(analytics.stars)
    st.dataframe(t, hide_index=True, column_config={
        "Coef.": st.column_config.NumberColumn(format="%.4f"),
        "Std. err.": st.column_config.NumberColumn(format="%.4f"),
        "t": st.column_config.NumberColumn(format="%.2f"),
        "p": st.column_config.NumberColumn(format="%.3f"),
    })
    theme.kpi_row([("N", f"{res.n:,}", "deals"), ("Clusters", f"{res.clusters:,}", "acquirers"),
                   ("R²", theme.num(res.r2, 3), f"adj. {theme.num(res.adj_r2, 3)}"),
                   ("RPR coefficient", theme.num(float(t.loc[t['Variable'].str.startswith('RPR'), 'Coef.'].iloc[0]), 4),
                    "change in outcome for RPR 0 → 1")])
    theme.note(f"Specification: <code>{res.spec}</code>. *** p&lt;0.01, ** p&lt;0.05, * p&lt;0.10. "
               "Associations, not causal effects: acquirers near their 52-week high may differ in "
               "ways the controls do not capture.")
except ValueError as exc:
    st.warning(f"Regression not estimated: {exc}")
