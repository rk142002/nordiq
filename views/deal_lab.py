import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine.lbo import LBOInputs, run_lbo, sensitivity
from ui import state, theme

_, meta, _ = state.dataset()
theme.page_header("04 · Deal Lab", "LBO returns model",
                  "Size an acquisition, finance it, run the operating case and see where the equity "
                  "return comes from.", meta, uses_data=False)

left, right = st.columns([1, 2.4], gap="large")

with left:
    with st.container(border=True):
        theme.section("Target")
        revenue = st.number_input("LTM revenue (EUR m)", 1.0, 5000.0, 20.0, step=1.0)
        margin = st.slider("Entry EBITDA margin (%)", 2.0, 40.0, 12.0, 0.5)
        growth = st.slider("Revenue growth p.a. (%)", -10.0, 30.0, 6.0, 0.5)
        exit_margin = st.slider("Exit-year EBITDA margin (%)", 2.0, 45.0, 13.0, 0.5)
        theme.section("Entry & exit")
        entry_x = st.slider("Entry EV / EBITDA (x)", 3.0, 20.0, 7.0, 0.25)
        exit_x = st.slider("Exit EV / EBITDA (x)", 3.0, 20.0, 7.0, 0.25)
        years = st.slider("Holding period (years)", 2, 8, 5)
        fees = st.slider("Transaction fees (% of EV)", 0.0, 5.0, 2.0, 0.25)
        theme.section("Financing")
        lev = st.slider("Senior debt / EBITDA (x)", 0.0, 6.5, 3.0, 0.25)
        rate = st.slider("Interest rate (%)", 0.0, 15.0, 7.0, 0.25)
        amort = st.slider("Mandatory amortisation (% of debt p.a.)", 0.0, 20.0, 5.0, 0.5)
        sweep = st.slider("Cash sweep (% of excess FCF)", 0.0, 100.0, 50.0, 5.0)
        with st.expander("Operating assumptions"):
            tax = st.slider("Tax rate (%)", 0.0, 35.0, 20.0, 0.5)
            da = st.slider("D&A (% of revenue)", 0.0, 15.0, 2.5, 0.25)
            capex = st.slider("Capex (% of revenue)", 0.0, 20.0, 3.0, 0.25)
            nwc = st.slider("NWC (% of incremental revenue)", 0.0, 40.0, 10.0, 1.0)
        hurdle = st.slider("Hurdle IRR for heatmaps (%)", 5.0, 35.0, 20.0, 1.0)

p = LBOInputs(revenue=revenue, ebitda_margin=margin / 100, exit_margin=exit_margin / 100,
              revenue_growth=growth / 100, entry_multiple=entry_x, exit_multiple=exit_x,
              debt_multiple=lev, interest_rate=rate / 100, amortisation=amort / 100,
              cash_sweep=sweep / 100, tax_rate=tax / 100, da_pct=da / 100, capex_pct=capex / 100,
              nwc_pct=nwc / 100, fees_pct=fees / 100, years=years)

with right:
    try:
        r = run_lbo(p)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    proj = r.projection
    theme.kpi_row([
        ("Entry EV", theme.eur(r.entry_ev), f"{theme.mult(entry_x, 1)} EBITDA {theme.eur(revenue * margin / 100)}"),
        ("Sponsor equity", theme.eur(r.entry_equity), f"{r.entry_equity / (r.entry_equity + r.entry_debt):.0%} of sources"),
        ("Exit equity", theme.eur(r.exit_equity), f"EV {theme.eur(r.exit_ev)}"),
        ("MOIC", theme.mult(r.moic), f"over {years} years"),
        ("IRR", theme.pct(r.irr), "below hurdle" if r.irr < hurdle / 100 else "clears hurdle"),
    ])
    for w in r.warnings:
        st.warning(w)

    theme.section("Value creation")
    c1, c2 = st.columns([3, 2])
    with c1:
        br = r.bridge
        measures = ["absolute"] + ["relative"] * (len(br) - 2) + ["total"]
        short = {"Entry equity": "Entry<br>equity", "EBITDA growth": "EBITDA<br>growth",
                 "Multiple change": "Multiple<br>change", "Debt paydown & cash": "Debt paydown<br>& cash",
                 "Fees": "Fees", "Exit equity": "Exit<br>equity"}
        fig = go.Figure(go.Waterfall(
            x=[short[d] for d in br["Driver"]], y=br["EUR m"], measure=measures,
            text=[theme.eur(v) for v in br["EUR m"]], textposition="outside",
            textfont=dict(color=theme.TEXT_2, size=11),
            increasing=dict(marker=dict(color=theme.S1)), decreasing=dict(marker=dict(color=theme.DIV_LOW)),
            totals=dict(marker=dict(color="#5a6270")),
            connector=dict(line=dict(color=theme.AXIS, width=1)),
            hovertemplate="€%{y:.2f}m<extra></extra>"))
        levels = br["EUR m"].iloc[:-1].cumsum()
        lo_, hi_ = float(min(levels.min(), br["EUR m"].iloc[-1], 0)), float(max(levels.max(), br["EUR m"].iloc[-1]))
        fig.update_layout(title="Equity bridge: entry to exit (EUR m)",
                          yaxis=dict(range=[lo_ * 1.18, hi_ * 1.18]), showlegend=False)
        theme.plot(fig, 340)
    with c2:
        fig = go.Figure(go.Bar(
            x=["Entry"] + [f"Y{y}" for y in proj["Year"]],
            y=[r.entry_debt] + list(proj["Closing debt"]), marker_color=theme.S1,
            hovertemplate="%{x}: debt €%{y:.2f}m<extra></extra>", name="Senior debt"))
        fig.update_layout(title="Senior debt outstanding (EUR m)", showlegend=False)
        theme.plot(fig, 340)
    gain = r.exit_equity - r.entry_equity
    if gain > 0:
        parts = r.bridge.set_index("Driver")["EUR m"]
        theme.note(
            f"Of the €{gain:.1f}m equity gain, EBITDA growth contributes "
            f"{parts['EBITDA growth'] / gain:.0%}, multiple change {parts['Multiple change'] / gain:.0%} and "
            f"debt paydown plus cash build-up {parts['Debt paydown & cash'] / gain:.0%}; fees take "
            f"{-parts['Fees'] / gain:.0%}.")

    theme.section("Sensitivity")
    c3, c4 = st.columns(2)

    def heat(grid: pd.DataFrame, title: str, xlab: str, ylab: str, xfmt, yfmt, center):
        z = grid.values.astype(float) * 100
        txt = [[("–" if np.isnan(v) else f"{v:.1f}%") for v in row] for row in z]
        span = max(np.nanmax(np.abs(z - hurdle)), 1.0) if np.isfinite(z).any() else 1.0
        fig = go.Figure(go.Heatmap(
            z=z, x=[xfmt(v) for v in grid.columns], y=[yfmt(v) for v in grid.index],
            text=txt, texttemplate="%{text}", textfont=dict(size=11, color="#ffffff"),
            colorscale=[[0, theme.DIV_LOW], [0.5, theme.DIV_MID], [1, theme.DIV_HIGH]],
            zmid=hurdle, zmin=hurdle - span, zmax=hurdle + span, xgap=2, ygap=2,
            colorbar=dict(title=dict(text="IRR %", font=dict(color=theme.TEXT_2)), thickness=10,
                          tickfont=dict(color=theme.TEXT_2)),
            hovertemplate=f"{xlab} %{{x}}<br>{ylab} %{{y}}<br>IRR %{{text}}<extra></extra>"))
        fig.update_layout(title=title, xaxis=dict(title=xlab, showgrid=False, type="category"),
                          yaxis=dict(title=ylab, showgrid=False, type="category"))
        cx, cy = list(grid.columns).index(center[0]), list(grid.index).index(center[1])
        fig.add_shape(type="rect", x0=cx - 0.5, x1=cx + 0.5, y0=cy - 0.5, y1=cy + 0.5,
                      line=dict(color="#ffffff", width=2))
        return fig

    with c3:
        ex = [round(entry_x + d, 2) for d in (-1.0, -0.5, 0.0, 0.5, 1.0)]
        xx = [round(exit_x + d, 2) for d in (-1.5, -0.75, 0.0, 0.75, 1.5)]
        g1 = sensitivity(p, "entry_multiple", [v for v in ex if v > 0], "exit_multiple", [v for v in xx if v > 0])
        theme.plot(heat(g1, "IRR: entry vs exit multiple", "Entry EV/EBITDA", "Exit EV/EBITDA",
                        lambda v: f"{v:.2f}x", lambda v: f"{v:.2f}x", (entry_x, exit_x)), 330)
    with c4:
        lv = [max(round(lev + d, 2), 0.0) for d in (-1.0, -0.5, 0.0, 0.5, 1.0)]
        gr = [round(p.revenue_growth + d, 4) for d in (-0.04, -0.02, 0.0, 0.02, 0.04)]
        g2 = sensitivity(p, "debt_multiple", sorted(set(lv)), "revenue_growth", gr)
        theme.plot(heat(g2, "IRR: leverage vs revenue growth", "Debt / EBITDA", "Revenue growth p.a.",
                        lambda v: f"{v:.2f}x", lambda v: f"{v * 100:.0f}%",
                        (max(round(lev, 2), 0.0), round(p.revenue_growth, 4))), 330)
    theme.note(f"Cells above the {hurdle:.0f}% hurdle are blue, below are red; grey is at the hurdle. "
               "The outlined cell is the current case.")

    theme.section("Projection (EUR m)")
    groups = [("Income statement", ["Revenue", "EBITDA", "EBITDA margin", "D&A", "EBIT", "Interest",
                                    "Tax", "Net income"]),
              ("Cash flow", ["Capex", "Change in NWC", "Free cash flow"]),
              ("Debt schedule", ["Opening debt", "Mandatory repayment", "Cash sweep", "Closing debt",
                                 "Cash", "Net debt"]),
              ("Credit metrics", ["Net debt / EBITDA", "Interest cover (EBITDA / interest)"])]

    def cell(name, v):
        if name == "EBITDA margin":
            return theme.pct(v)
        if "/" in name:
            return theme.mult(v, 1)
        return f"({abs(v):,.2f})" if v < -1e-12 else f"{v:,.2f}"

    head = "".join(f'<th style="text-align:right">Year {y}</th>' for y in proj["Year"])
    body = ""
    for gname, items in groups:
        body += (f'<tr><td colspan="{len(proj) + 1}" style="color:{theme.TEXT_2};font-size:.68rem;'
                 f'letter-spacing:.12em;text-transform:uppercase;padding-top:.8rem">{gname}</td></tr>')
        for name in items:
            strong = name in ("EBITDA", "Free cash flow", "Closing debt")
            vals = "".join(f'<td class="num">{cell(name, v)}</td>' for v in proj[name])
            label = f"<b>{html.escape(name)}</b>" if strong else html.escape(name)
            body += f"<tr><td>{label}</td>{vals}</tr>"
    st.markdown(f'<table class="nq-table"><tr><th></th>{head}</tr>{body}</table>', unsafe_allow_html=True)
    theme.note("Negative values in parentheses. Interest is on opening debt.")

    c5, c6 = st.columns(2)
    with c5:
        theme.section("Sources & uses (EUR m)")
        st.dataframe(r.sources_uses, hide_index=True, column_config={
            "Sources (EUR m)": st.column_config.NumberColumn(format="%.2f"),
            "Uses (EUR m)": st.column_config.NumberColumn(format="%.2f")})
    with c6:
        theme.section("Model conventions")
        theme.note("Annual model. Debt sized on entry EBITDA, one senior tranche, interest on "
                   "opening balance, no interest on cash. Tax on positive EBT only, no loss "
                   "carry-forward. FCF = net income + D&A − capex − ΔNWC. Exit equity = exit EV − "
                   "debt + cash, floored at zero. No dividends or recaps. Illustrative only, not "
                   "an investment recommendation.")
