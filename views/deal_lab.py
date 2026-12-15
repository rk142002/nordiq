import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine import analytics, schema
from engine.lbo import LBOInputs, run_lbo, sensitivity
from engine.memo import MemoContext, build_pdf, recommendation, risk_flags
from engine.montecarlo import MCSettings, max_entry_multiple, scenarios, simulate, summarise, tornado
from ui import state, theme

df, meta, _ = state.dataset()
theme.page_header("04 · Deal Lab", "LBO returns model",
                  "Size an acquisition, finance it, run the operating case and see where the equity "
                  "return comes from.", meta, uses_data=False)

left, right = st.columns([1, 2.4], gap="large")

with left:
    with st.container(border=True):
        theme.section("Deal")
        project = st.text_input("Project name", "Aurora", max_chars=40)
        sectors = sorted(df["sector"].dropna().unique())
        t_sector = st.selectbox("Target sector", sectors,
                                index=sectors.index("Industrials") if "Industrials" in sectors else 0)
        cc = st.columns(2)
        t_country = cc[0].selectbox("Country", list(schema.COUNTRIES), format_func=schema.COUNTRIES.get)
        t_status = cc[1].selectbox("Target type", schema.TARGET_STATUSES)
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
        hurdle = st.slider("Hurdle IRR (%)", 5.0, 35.0, 20.0, 1.0)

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

    tab_base, tab_risk, tab_memo = st.tabs(["Base case", "Return risk", "IC memo"])

    with tab_base:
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

    # ============================================================== return risk
    with tab_risk:
        with st.expander("Simulation settings", expanded=False):
            a, b, c3_ = st.columns(3)
            n_paths = a.select_slider("Paths", [1000, 5000, 10000, 20000], value=10000)
            g_sd = b.slider("Growth volatility (pp)", 0.0, 10.0, 3.0, 0.5)
            m_sd = c3_.slider("Exit margin volatility (pp)", 0.0, 5.0, 1.0, 0.25)
            a2, b2, c4_ = st.columns(3)
            x_sd = a2.slider("Exit multiple volatility (x)", 0.0, 3.0, 1.0, 0.25)
            r_sd = b2.slider("Interest rate volatility (pp)", 0.0, 4.0, 1.0, 0.25)
            rho = c4_.slider("Growth ↔ exit multiple correlation", -0.9, 0.9, 0.3, 0.1)
        mcs = MCSettings(n=n_paths, growth_sd=g_sd / 100, margin_sd=m_sd / 100, exit_multiple_sd=x_sd,
                         rate_sd=r_sd / 100, rho_growth_multiple=rho)
        sim = simulate(p, mcs)
        mc = summarise(sim, hurdle / 100)
        max_x = max_entry_multiple(p, hurdle / 100)
        st.session_state["nq_mc"] = (mc, sim["irr"].values)
        theme.kpi_row([
            ("Median IRR", theme.pct(mc["p50"]), f"base case {theme.pct(r.irr)}"),
            ("P10 – P90", f"{mc['p10'] * 100:.1f}–{mc['p90'] * 100:.1f}%", f"{mc['n']:,} paths"),
            (f"P(IRR ≥ {hurdle:.0f}%)", theme.pct(mc["prob_hurdle"], 0), "share of paths clearing hurdle"),
            ("P(loss)", theme.pct(mc["prob_loss"]), "MOIC below 1.0x"),
            ("Max entry @ hurdle", theme.mult(max_x, 1) if max_x else "none",
             f"vs {theme.mult(entry_x, 1)} assumed"),
        ])
        theme.section("Distribution of outcomes")
        irr_pct = np.clip(sim["irr"].values, -0.5, 1.0) * 100
        edges = np.linspace(irr_pct.min(), irr_pct.max(), 61)
        counts, edges = np.histogram(irr_pct, bins=edges)
        centers = (edges[:-1] + edges[1:]) / 2
        above = centers >= hurdle
        fig = go.Figure()
        fig.add_trace(go.Bar(x=centers[~above], y=counts[~above], name="Below hurdle", marker_color=theme.DIV_LOW,
                             marker_line_width=0, hovertemplate="IRR %{x:.1f}%: %{y} paths<extra></extra>"))
        fig.add_trace(go.Bar(x=centers[above], y=counts[above], name="Above hurdle", marker_color=theme.S1,
                             marker_line_width=0, hovertemplate="IRR %{x:.1f}%: %{y} paths<extra></extra>"))
        fig.add_vline(x=hurdle, line=dict(color=theme.TEXT, width=1, dash="dash"),
                      annotation_text=f"hurdle {hurdle:.0f}%", annotation_font=dict(color=theme.TEXT, size=11))
        fig.add_vline(x=r.irr * 100, line=dict(color=theme.TEXT_2, width=1),
                      annotation_text=f"base {r.irr * 100:.1f}%", annotation_position="top left",
                      annotation_font=dict(color=theme.TEXT_2, size=11))
        fig.update_layout(title=f"Simulated IRR across {mc['n']:,} paths", bargap=0.08, barmode="overlay",
                          xaxis_title="IRR (%)", yaxis_title="Paths")
        theme.plot(fig, 340)

        c5, c6 = st.columns([3, 2])
        with c5:
            t = tornado(p)
            base_irr = float(t["base"].iloc[0]) * 100
            fig = go.Figure()
            fig.add_trace(go.Bar(y=t["driver"], x=t["downside_irr"] * 100 - base_irr, base=base_irr,
                                 orientation="h", name="Downside", marker_color=theme.DIV_LOW,
                                 text=[f"{v * 100:.1f}%" for v in t["downside_irr"]], textposition="outside",
                                 textfont=dict(color=theme.TEXT_2, size=11), cliponaxis=False,
                                 hovertemplate="%{y}: IRR %{text}<extra>downside</extra>"))
            fig.add_trace(go.Bar(y=t["driver"], x=t["upside_irr"] * 100 - base_irr, base=base_irr,
                                 orientation="h", name="Upside", marker_color=theme.S1,
                                 text=[f"{v * 100:.1f}%" for v in t["upside_irr"]], textposition="outside",
                                 textfont=dict(color=theme.TEXT_2, size=11), cliponaxis=False,
                                 hovertemplate="%{y}: IRR %{text}<extra>upside</extra>"))
            fig.add_vline(x=base_irr, line=dict(color=theme.TEXT, width=1))
            lo_, hi_ = float(t["downside_irr"].min()) * 100, float(t["upside_irr"].max()) * 100
            pad = max((hi_ - lo_) * 0.22, 1.5)
            fig.update_layout(title="What moves the IRR (one driver at a time)", barmode="overlay",
                              xaxis=dict(title="IRR (%)", showgrid=True, range=[lo_ - pad, hi_ + pad]),
                              yaxis=dict(showgrid=False), margin=dict(l=10, r=10, t=44, b=10))
            theme.plot(fig, 340)
        with c6:
            sc = scenarios(p)
            rows = "".join(
                f"<tr><td>{html.escape(row['Case'])}</td><td class='num'>{row['Revenue growth'] * 100:.1f}%</td>"
                f"<td class='num'>{row['Exit multiple']:.1f}x</td><td class='num'>{row['MOIC']:.2f}x</td>"
                f"<td class='num'><b>{row['IRR'] * 100:.1f}%</b></td></tr>" for _, row in sc.iterrows())
            st.markdown("<div style='font-size:13px;color:#e8eaed;margin:6px 0 10px 2px'>Downside · base · upside</div>"
                        "<table class='nq-table'><tr><th>Case</th><th style='text-align:right'>Growth</th>"
                        "<th style='text-align:right'>Exit</th><th style='text-align:right'>MOIC</th>"
                        f"<th style='text-align:right'>IRR</th></tr>{rows}</table>", unsafe_allow_html=True)
            theme.note("Downside: growth −3 pp, exit margin −1 pp, exit multiple −1.0x. Upside: the reverse. "
                       "Tornado: each driver moved alone (growth ±3 pp, margin ±1 pp, multiples ±1.0x, "
                       "leverage ±1.0x, rate ±2 pp).")
        theme.note("Simulation: each path draws its own revenue growth, exit margin, exit multiple and interest "
                   "rate and runs the full annual model. With all volatilities at zero it reproduces the base case "
                   "exactly (unit-tested).")

    # ============================================================== IC memo
    with tab_memo:
        comps = analytics.comparables(df, t_sector, t_country, r.entry_ev, None, t_status, k=12)
        ctx = MemoContext(project=project.strip() or "Aurora", sector=t_sector, country=t_country,
                          target_status=t_status, hurdle=hurdle / 100, result=r, mc=mc,
                          mc_irr=sim["irr"].values, tornado=t, scenarios=sc, max_entry=max_x,
                          comps=comps, synthetic=meta.synthetic)
        flags = risk_flags(ctx)
        label, colour, why = recommendation(ctx, flags)
        ui_colour = {"#0a7d1c": theme.GOOD, "#b37400": theme.WARN, "#c62f30": theme.CRIT}.get(colour, theme.TEXT)
        st.markdown(
            f"<div style='border-left:3px solid {ui_colour};background:{theme.SURFACE};padding:.9rem 1.1rem;"
            f"border-radius:4px;margin-bottom:.8rem'><div class='nq-eyebrow'>Preliminary recommendation · "
            f"Project {html.escape(ctx.project)}</div><div style='font-size:1.15rem;font-weight:700;color:{ui_colour};"
            f"margin:.25rem 0'>{html.escape(label)}</div><div style='color:{theme.TEXT};font-size:.9rem'>"
            f"{html.escape(why)}</div></div>", unsafe_allow_html=True)

        a, b = st.columns([3, 2])
        with a:
            theme.section("Risks and diligence questions")
            sev_c = {"High": theme.CRIT, "Medium": theme.WARN, "Standard": theme.TEXT_2}
            rows = "".join(
                f"<tr><td><span style='color:{sev_c[f.severity]};font-weight:600'>{f.severity}</span></td>"
                f"<td><b>{html.escape(f.title)}</b><br><span style='color:{theme.TEXT_2}'>{html.escape(f.detail)}</span></td>"
                f"<td>{html.escape(f.question)}</td></tr>" for f in flags)
            st.markdown("<table class='nq-table'><tr><th>Severity</th><th>Issue</th><th>Question for diligence</th>"
                        f"</tr>{rows}</table>", unsafe_allow_html=True)
        with b:
            theme.section("The memo")
            theme.note("A three-page investment committee memo: recommendation and price discipline, "
                       "investment case and value bridge, downside/base/upside returns, simulated IRR "
                       "distribution, tornado, sensitivity grid, comparable Nordic deals, and a "
                       "risk-to-question diligence list. Every number comes from the model on this page; "
                       "no AI writes the memo.")
            st.write("")
            key = (p, hurdle, project, t_sector, t_country, t_status, n_paths, g_sd, m_sd, x_sd, r_sd, rho, meta.path)
            if st.button("Build IC memo (PDF)", type="primary", width="stretch"):
                with st.spinner("Rendering memo…"):
                    st.session_state["nq_memo"] = (key, build_pdf(ctx))
            memo = st.session_state.get("nq_memo")
            if memo and memo[0] == key:
                st.download_button("Download IC memo", memo[1], f"IC_memo_Project_{ctx.project.replace(' ', '_')}.pdf",
                                   "application/pdf", width="stretch")
                st.caption(f"{len(memo[1]) / 1024:.0f} KB · reflects the current inputs")
            elif memo:
                st.caption("Inputs changed since the last build. Build again to refresh the memo.")
            theme.section("Closest historical comparables")
            cv = comps[["year", "acquirer", "deal_value_eur_m", "pm_abn_oroa_post"]].head(8).copy()
            cv["pm_abn_oroa_post"] = cv["pm_abn_oroa_post"] * 100
            st.dataframe(cv, hide_index=True, placeholder="–", column_config={
                "year": st.column_config.NumberColumn("Year", format="%d"), "acquirer": "Acquirer",
                "deal_value_eur_m": st.column_config.NumberColumn("EUR m", format="%.0f"),
                "pm_abn_oroa_post": st.column_config.NumberColumn("PM abn. %", format="%.1f")})
            if meta.synthetic:
                theme.note("Demo mode: comparables are synthetic records.")
