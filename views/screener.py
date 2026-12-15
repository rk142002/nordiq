import re

import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine import analytics, schema
from engine.analytics import ScreenFilters
from ui import state, theme

df, meta, _ = state.dataset()
theme.page_header("02 · Deal Screener", "Transaction discovery",
                  "Filter the historical deal universe, open a deal profile, find comparables "
                  "or query the data with SQL.", meta)


def _opts(col: str, order: list | None = None) -> list:
    vals = [v for v in df[col].dropna().unique()]
    return [o for o in order if o in vals] + sorted(v for v in vals if v not in order) if order else sorted(vals)


# ------------------------------------------------------------------ filters
y_min, y_max = int(df["year"].min()), int(df["year"].max())
v_max = float(np.ceil(df["deal_value_eur_m"].max()))
with st.container(border=True):
    a, b, c, d = st.columns([1.3, 1, 1.6, 1.2])
    years = a.slider("Announcement year", y_min, y_max, (y_min, y_max))
    countries = b.multiselect("Acquirer country", _opts("acquirer_country", list(schema.COUNTRIES)),
                              format_func=lambda k: schema.COUNTRIES.get(k, k), placeholder="All")
    sectors = c.multiselect("Sector", _opts("sector"), placeholder="All")
    statuses = d.multiselect("Target status", _opts("target_status", schema.TARGET_STATUSES), placeholder="All")
    e, f, g, h = st.columns([1.3, 1, 1.6, 1.2])
    payments = e.multiselect("Payment", _opts("payment", schema.PAYMENTS), placeholder="All")
    xb = f.segmented_control("Geography", ["All", "Domestic", "Cross-border"], default="All") or "All"
    vmin, vmax = g.columns(2)
    lo = vmin.number_input("Deal value from (EUR m)", 0.0, v_max, 0.0, step=5.0)
    hi = vmax.number_input("to (EUR m)", 0.0, v_max, v_max, step=50.0)
    rpr = h.slider("RPR range", 0.0, 1.0, (0.0, 1.0), step=0.05)
    text = st.text_input("Search acquirer or target", placeholder="e.g. Systems, AB, Oy …")

flt = ScreenFilters(years=years, countries=countries or None, sectors=sectors or None,
                    statuses=statuses or None, payments=payments or None, cross_border=xb,
                    value_range=(lo, hi), rpr_range=rpr, text=text.strip())
sel = analytics.screen(df, flt)
hd = analytics.headline(sel)
theme.kpi_row([
    ("Matching deals", f"{hd['deals']:,}", f"of {len(df):,}"),
    ("Acquirers", f"{hd['acquirers']:,}", "ultimate parents"),
    ("Median deal value", theme.eur(hd["median_value"]), f"total {theme.eur(hd['total_value'], 0)}"),
    ("Median RPR", theme.num(hd["median_rpr"], 3), "price / 52-week high"),
    ("Median post IA-OROA", theme.pct(hd["median_post"]), "years +1…+3"),
])
st.write("")

tab_res, tab_comp, tab_sql = st.tabs(["Results", "Comparables", "SQL console"])

# ------------------------------------------------------------------ results
SHOW = ["deal_id", "announce_date", "acquirer", "acquirer_country", "target", "target_country",
        "sector", "target_status", "payment", "deal_value_eur_m", "rel_size", "rpr",
        "car_m5_p1", "ia_oroa_pre", "ia_oroa_post", "pm_abn_oroa_post"]
with tab_res:
    view = sel[SHOW].copy()
    for col in schema.PERCENT_COLS & set(SHOW):
        view[col] = view[col] * 100
    cfg = {c: st.column_config.Column(schema.LABELS.get(c, c)) for c in SHOW}
    cfg["announce_date"] = st.column_config.DateColumn("Announced", format="YYYY-MM-DD")
    cfg["deal_value_eur_m"] = st.column_config.NumberColumn("Value (EUR m)", format="%.1f")
    cfg["rpr"] = st.column_config.NumberColumn("RPR", format="%.3f")
    for col in schema.PERCENT_COLS & set(SHOW):
        cfg[col] = st.column_config.NumberColumn(schema.LABELS[col] + " %", format="%.1f")
    st.caption("Select a row to open the deal profile. Percent columns are in %.")
    ev = st.dataframe(view, column_config=cfg, hide_index=True, height=380, placeholder="–",
                      on_select="rerun", selection_mode="single-row", key="screen_table")
    st.download_button("Download selection (CSV)", sel[SHOW].to_csv(index=False).encode("utf-8"),
                       "nordiq_screen.csv", "text/csv")

    rows = ev.selection.rows if ev is not None else []
    if rows:
        deal = sel.iloc[rows[0]]
        theme.section(f"Deal profile · {deal['deal_id']}")
        st.markdown(f"#### {deal['acquirer']} → {deal['target']}")
        st.caption(f"{schema.COUNTRIES.get(deal['acquirer_country'], deal['acquirer_country'])} acquirer · "
                   f"{deal['sector']} · {deal['target_status']} target · {deal['payment']} · "
                   f"{'cross-border' if deal['cross_border'] == True else 'domestic'} · "
                   f"announced {pd.Timestamp(deal['announce_date']).date() if pd.notna(deal['announce_date']) else '–'}")
        metrics = [("deal_value_eur_m", theme.eur), ("rel_size", theme.pct), ("rpr", lambda x: theme.num(x, 3)),
                   ("car_m5_p1", theme.pct), ("ia_oroa_pre", theme.pct), ("ia_oroa_post", theme.pct),
                   ("pm_abn_oroa_post", theme.pct)]
        items = []
        for col, fmt in metrics:
            v = deal[col]
            pctile = (df[col] < v).mean() if pd.notna(v) else np.nan
            items.append((schema.LABELS[col], fmt(v),
                          f"{theme.ordinal(round(pctile * 100))} percentile" if pctile == pctile else "no data"))
        theme.kpi_row(items[:4])
        st.write("")
        theme.kpi_row(items[4:] + [("Peers", f"{(df['sector'] == deal['sector']).sum() - 1}",
                                    "other deals in sector")])
        theme.note("Percentiles are within the full loaded universe, not the filtered selection.")

# ------------------------------------------------------------------ comparables
with tab_comp:
    theme.note("Describe a hypothetical transaction. NORDIQ ranks historical deals by similarity "
               "(log deal value, log relative size, sector, acquirer country, target status) and "
               "shows how acquirers performed after them. Outcomes are acquirer-level operating "
               "metrics, not transaction multiples.")
    with st.form("comps"):
        a, b, c = st.columns(3)
        sector = a.selectbox("Sector", _opts("sector"))
        country = b.selectbox("Acquirer country", _opts("acquirer_country", list(schema.COUNTRIES)),
                              format_func=lambda k: schema.COUNTRIES.get(k, k))
        status = c.selectbox("Target status", _opts("target_status", schema.TARGET_STATUSES))
        a2, b2, c2 = st.columns(3)
        value = a2.number_input("Deal value (EUR m)", 1.0, 50000.0, 40.0, step=5.0)
        rel = b2.number_input("Relative size (% of acquirer market cap)", 1.0, 400.0, 20.0, step=1.0)
        k = c2.slider("Number of comparables", 5, 40, 15)
        st.form_submit_button("Find comparables", type="primary")
    comps = analytics.comparables(df, sector, country, value, rel / 100, status, k=k)
    left, right = st.columns([3, 2])
    with left:
        cv = comps[["deal_id", "year", "acquirer", "target", "sector", "acquirer_country", "target_status",
                    "deal_value_eur_m", "rel_size", "ia_oroa_post", "pm_abn_oroa_post",
                    "similarity_distance"]].copy()
        for col in ["rel_size", "ia_oroa_post", "pm_abn_oroa_post"]:
            cv[col] = cv[col] * 100
        st.dataframe(cv, hide_index=True, height=420, column_config={
            "deal_id": "Deal ID", "year": st.column_config.NumberColumn("Year", format="%d"),
            "acquirer": "Acquirer", "target": "Target", "sector": "Sector", "acquirer_country": "Country",
            "target_status": "Target",
            "deal_value_eur_m": st.column_config.NumberColumn("Value (EUR m)", format="%.1f"),
            "rel_size": st.column_config.NumberColumn("Rel. size %", format="%.1f"),
            "ia_oroa_post": st.column_config.NumberColumn("Post IA-OROA %", format="%.1f"),
            "pm_abn_oroa_post": st.column_config.NumberColumn("PM abn. OROA %", format="%.1f"),
            "similarity_distance": st.column_config.ProgressColumn(
                "Distance", format="%.2f", min_value=0.0,
                max_value=float(max(comps["similarity_distance"].max(), 1e-6))),
        })
    with right:
        s = comps.dropna(subset=["pm_abn_oroa_post"]).sort_values("pm_abn_oroa_post")
        uni_med = df["pm_abn_oroa_post"].median()
        fig = go.Figure(go.Scatter(
            x=s["pm_abn_oroa_post"] * 100, y=s["acquirer"].str.slice(0, 26) + " · " + s["year"].astype(str),
            mode="markers", marker=dict(size=10, color=theme.S1, line=dict(width=2, color=theme.SURFACE)),
            hovertemplate="%{y}<br>PM abnormal OROA %{x:.1f}%<extra></extra>"))
        fig.add_vline(x=uni_med * 100, line=dict(color=theme.TEXT_2, width=1, dash="dot"),
                      annotation_text="universe median", annotation_font=dict(color=theme.TEXT_2, size=10))
        fig.add_vline(x=0, line=dict(color=theme.AXIS, width=1))
        fig.update_layout(title="Comparables: post-deal abnormal OROA", xaxis_title="PM abnormal OROA (%)",
                          yaxis=dict(showgrid=False, tickfont=dict(size=10)), xaxis=dict(showgrid=True))
        theme.plot(fig, 420)
    summ = analytics.outcome_summary(comps)
    for col in ["Median", "Mean", "Share > 0", "P25", "P75"]:
        summ[col] = summ[col] * 100
    st.dataframe(summ, hide_index=True, column_config={
        c: st.column_config.NumberColumn(c + " %", format="%.1f") for c in ["Median", "Mean", "Share > 0", "P25", "P75"]})

# ------------------------------------------------------------------ SQL
with tab_sql:
    theme.note("Sandboxed DuckDB over the table <code>deals</code> (the full loaded universe). "
               "Only a single SELECT / WITH statement runs; file and network access are disabled.")
    default = ("SELECT sector,\n       COUNT(*) AS deals,\n       ROUND(MEDIAN(deal_value_eur_m), 1) AS median_value_eur_m,\n"
               "       ROUND(AVG(pm_abn_oroa_post) * 100, 2) AS avg_pm_abn_oroa_pct\n"
               "FROM deals\nGROUP BY sector\nORDER BY deals DESC")
    q = st.text_area("Query", default, height=210)
    if st.button("Run query", type="primary"):
        if not re.match(r"^\s*(select|with)\b", q, flags=re.I) or ";" in q.strip().rstrip(";"):
            st.error("Only a single SELECT or WITH statement is allowed.")
        else:
            # Sandboxed: no file system or network access, configuration locked.
            con = duckdb.connect(config={"enable_external_access": False})
            try:
                con.register("deals", df.drop(columns=["is_public", "is_stock"], errors="ignore"))
                con.execute("SET lock_configuration = true")
                st.dataframe(con.execute(q).df(), hide_index=True)
            except Exception as exc:  # shown to the user, not swallowed
                st.error(f"Query failed: {exc}")
            finally:
                con.close()
    with st.expander("Columns in `deals`"):
        st.write(", ".join(c for c in df.columns if c not in ("is_public", "is_stock")))
