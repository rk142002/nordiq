import html
import json
import time

import numpy as np
import pydeck as pdk
import streamlit as st

from engine import data_loader, geo
from ui import state, theme

df, meta, _ = state.dataset()
ROOT = data_loader.ROOT
findings_path = ROOT / "config" / "thesis_findings.json"
F = json.loads(findings_path.read_text(encoding="utf-8")) if findings_path.exists() else None
funnel = {s["step"]: s["deals"] for s in data_loader.load_funnel()["steps"]}
sample = (F or {}).get("sample", {"screened": 19430, "control_deals": 1771, "base": 606, "regression": 438})

# ------------------------------------------------------------------ hero
HERO = """
<style>
  :root { --ink:#e8eaed; --ink2:#9c9c9c; --blue:#338ced; --line:#262a31; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:transparent; font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; color:var(--ink); overflow:hidden; }
  .hero { position:relative; padding:46px 8px 10px 8px; }
  .grid { position:absolute; inset:0; pointer-events:none; opacity:.55;
          background-image:linear-gradient(var(--line) 1px, transparent 1px), linear-gradient(90deg, var(--line) 1px, transparent 1px);
          background-size:56px 56px; mask-image:radial-gradient(ellipse 70% 80% at 30% 20%, #000 20%, transparent 75%);
          -webkit-mask-image:radial-gradient(ellipse 70% 80% at 30% 20%, #000 20%, transparent 75%); }
  .glow { position:absolute; width:520px; height:520px; left:-120px; top:-220px; border-radius:50%;
          background:radial-gradient(circle, rgba(51,140,237,.20), transparent 65%); pointer-events:none; }
  .rel { position:relative; }
  .eyebrow { font-size:11px; letter-spacing:.24em; color:var(--ink2); text-transform:uppercase; display:flex; gap:14px; align-items:center; }
  .pill { border:1px solid rgba(255,255,255,.12); padding:4px 10px; border-radius:999px; letter-spacing:.08em; font-size:10.5px; }
  h1 { font-size:46px; line-height:1.06; font-weight:700; letter-spacing:-.02em; margin-top:18px; max-width:880px; }
  h1 em { font-style:normal; color:var(--blue); }
  .lede { font-size:16px; line-height:1.55; color:var(--ink2); margin-top:16px; max-width:760px; }
  .funnel { display:flex; align-items:stretch; gap:0; margin-top:34px; max-width:1100px; }
  .step { flex:1; padding:14px 18px; border-left:1px solid rgba(255,255,255,.10); opacity:0; transform:translateY(8px);
          animation:rise .7s ease forwards; }
  .step:first-child { border-left:none; padding-left:0; }
  .num { font-size:34px; font-weight:700; font-variant-numeric:tabular-nums; letter-spacing:-.01em; }
  .lab { font-size:11px; letter-spacing:.12em; text-transform:uppercase; color:var(--ink2); margin-top:6px; }
  .bar { height:3px; background:var(--blue); margin-top:12px; border-radius:2px; transform-origin:left; transform:scaleX(0);
         animation:grow 1.2s cubic-bezier(.2,.7,.2,1) forwards; }
  .fade { opacity:0; animation:rise .8s ease forwards; }
  @keyframes rise { to { opacity:1; transform:none; } }
  @keyframes grow { to { transform:scaleX(var(--w)); } }
</style>
<div class="hero">
  <div class="grid"></div><div class="glow"></div>
  <div class="rel">
    <div class="eyebrow fade" style="animation-delay:.05s"><span>NORDIQ &nbsp;·&nbsp; Nordic M&amp;A Intelligence</span>
      <span class="pill">Built on a BSc thesis in finance · Aalto University</span></div>
    <h1 class="fade" style="animation-delay:.15s">Do acquirers trading near their <em>52-week high</em> make better deals?</h1>
    <p class="lede fade" style="animation-delay:.3s">A research question turned into a deal tool. Nordic M&amp;A records from LSEG were screened
      down to control acquisitions by listed Finnish, Swedish, Norwegian and Danish acquirers, then linked to what happened to
      their operating performance afterwards. NORDIQ puts that pipeline in the hands of a deal team: screening, comparables,
      post-deal evidence, an LBO with return risk, and a one-click investment committee memo.</p>
    <div class="funnel">
      __STEPS__
    </div>
  </div>
</div>
<script>
  const ease = t => 1 - Math.pow(1 - t, 3);
  document.querySelectorAll('[data-count]').forEach((el, i) => {
    const target = +el.dataset.count, dur = 1500, delay = 350 + i * 160;
    setTimeout(() => {
      const t0 = performance.now();
      const tick = now => { const p = Math.min((now - t0) / dur, 1);
        el.textContent = Math.round(target * ease(p)).toLocaleString('en-US');
        if (p < 1) requestAnimationFrame(tick); };
      requestAnimationFrame(tick);
    }, delay);
  });
</script>
"""
steps = [(sample["screened"], "LSEG deal records screened"), (sample["control_deals"], "control acquisitions"),
         (sample["base"], "deals in the base sample"), (sample["regression"], "in the regression sample")]
top = steps[0][0]
step_html = "".join(
    f'<div class="step" style="animation-delay:{.35 + i * .16:.2f}s"><div class="num" data-count="{n}">0</div>'
    f'<div class="lab">{html.escape(lab)}</div>'
    f'<div class="bar" style="--w:{max(np.log10(n) / np.log10(top), .08):.3f};animation-delay:{.5 + i * .16:.2f}s"></div></div>'
    for i, (n, lab) in enumerate(steps))
st.iframe(HERO.replace("__STEPS__", step_html), height=470)  # trusted, static HTML

# ------------------------------------------------------------------ findings
if F:
    theme.section(f"What the research found · {F['source']}")
    cols = st.columns(len(F["findings"]))
    for col, f in zip(cols, F["findings"]):
        col.markdown(
            f"<div class='nq-kpi' style='padding:1.1rem 1.2rem;min-height:230px'>"
            f"<div style='font-size:2.1rem;font-weight:700;color:{theme.S1};letter-spacing:-.01em'>{html.escape(f['value'])}</div>"
            f"<div style='color:{theme.TEXT};font-size:.98rem;line-height:1.4;margin:.35rem 0 .6rem 0'>{html.escape(f['label'])}</div>"
            f"<div class='nq-note'>{html.escape(f['detail'])}</div></div>", unsafe_allow_html=True)
    st.write("")
    theme.note(html.escape(F["caveat"]))

# ------------------------------------------------------------------ deal flows
theme.section("Where Nordic acquirers buy")
y_min, y_max = int(df["year"].min()), int(df["year"].max())
ctrl = st.columns([3, 1])
yr = ctrl[0].slider("Announcement years", y_min, y_max, (y_min, y_max), key="flow_years")
play = ctrl[1].button("▶ Play the years", width="stretch")

SRC_RGB, DST_RGB, DOM_RGB = [51, 140, 237], [231, 102, 36], [0, 168, 136]


def make_deck(y_from: int, y_to: int) -> pdk.Deck:
    g = geo.corridors(df, year_to=y_to, year_from=y_from)
    cross, dom = g[~g["domestic"]].copy(), g[g["domestic"]].copy()
    cross["w"] = 1.5 + 2.2 * np.log1p(cross["deals"])
    cross["tip"] = cross.apply(lambda r: f"{r['src_name']} → {r['dst_name']}: {r['deals']} deals, "
                                         f"€{r['value']:,.0f}m", axis=1)
    dom["r"] = 22000 + 9000 * np.sqrt(dom["deals"])
    dom["tip"] = dom.apply(lambda r: f"{r['src_name']}: {r['deals']} domestic deals, €{r['value']:,.0f}m", axis=1)
    layers = [
        pdk.Layer("ScatterplotLayer", dom, get_position=["src_lon", "src_lat"], get_radius="r",
                  get_fill_color=DOM_RGB + [120], get_line_color=DOM_RGB + [230], stroked=True,
                  line_width_min_pixels=1, pickable=True),
        pdk.Layer("ArcLayer", cross, get_source_position=["src_lon", "src_lat"],
                  get_target_position=["dst_lon", "dst_lat"], get_source_color=SRC_RGB + [220],
                  get_target_color=DST_RGB + [220], get_width="w", get_height=0.35, great_circle=True,
                  pickable=True, auto_highlight=True),
    ]
    view = pdk.ViewState(latitude=51.0, longitude=-12.0, zoom=2.05, pitch=40, bearing=-6)
    return pdk.Deck(layers=layers, initial_view_state=view, map_provider="carto",
                    map_style=pdk.map_styles.CARTO_DARK, tooltip={"text": "{tip}"})


left, right = st.columns([3, 1.15])
with left:
    holder = st.empty()
    if play:
        for y in range(y_min, y_max + 1):
            holder.pydeck_chart(make_deck(y_min, y), height=520)
            time.sleep(0.32)
    else:
        holder.pydeck_chart(make_deck(*yr), height=520)
with right:
    sel = df[df["year"].between(*((y_min, y_max) if play else yr))]
    g = geo.corridors(sel)
    cross = g[~g["domestic"]]
    n_cross = int(sel["cross_border"].fillna(False).astype(bool).sum())
    nordic_out = cross[~cross["dst"].isin(["FI", "SE", "NO", "DK"])]["deals"].sum()
    theme.kpi_row([("Cross-border", theme.pct(n_cross / len(sel), 0) if len(sel) else "–",
                    f"{n_cross:,} of {len(sel):,} deals")])
    st.write("")
    theme.kpi_row([("Outside the Nordics", f"{int(nordic_out):,}", "cross-border deals")])
    st.write("")
    rows = "".join(f"<tr><td>{html.escape(r.src)} → {html.escape(r.dst)}</td><td class='num'>{r.deals}</td></tr>"
                   for r in cross.head(7).itertuples())
    st.markdown("<table class='nq-table'><tr><th>Top corridors</th><th style='text-align:right'>Deals</th></tr>"
                f"{rows}</table>", unsafe_allow_html=True)
theme.note("Arcs run from the acquirer's country (blue) to the target's (orange); circles are domestic deals. "
           + ("<b>Demo mode:</b> flows come from the synthetic dataset." if meta.synthetic
              else "Flows from the private dataset; deals without a target country are left out."))

# ------------------------------------------------------------------ explore
theme.section("Explore")
cards = [
    ("views/screener.py", "Deal Screener", ":material/filter_alt:",
     "Filter the deal universe, open deal profiles, find comparables, query with SQL."),
    ("views/performance.py", "Performance", ":material/monitoring:",
     "Post-deal operating performance by RPR quintile and a regression builder with clustered errors."),
    ("views/deal_lab.py", "Deal Lab", ":material/calculate:",
     "LBO model, Monte Carlo return risk, price discipline and a one-click IC memo."),
    ("views/ask.py", "Ask NORDIQ", ":material/forum:",
     "Ask in plain English; every number is computed by the app's own engine, with the working shown."),
]
cols = st.columns(4)
for col, (page, label, icon, text) in zip(cols, cards):
    with col.container(border=True):
        st.page_link(page, label=label, icon=icon)
        theme.note(text)
