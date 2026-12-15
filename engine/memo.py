"""Investment committee memo: deterministic content and PDF rendering.

Every number and every sentence comes from the Deal Lab case, the simulation and the
deal database through fixed rules below. No language model is involved, so the memo
is reproducible and auditable.
"""
from __future__ import annotations

import datetime as dt
import io
from dataclasses import dataclass, field
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_LEFT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import mm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,  # noqa: E402
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from .lbo import LBOResult, sensitivity  # noqa: E402

COUNTRY = {"FI": "Finland", "SE": "Sweden", "NO": "Norway", "DK": "Denmark"}

# Print palette (light).
INK, INK2, RULE = "#191919", "#666666", "#e7e7e7"
ACCENT, BLUE, RED = "#1b64be", "#257de0", "#ec4647"
GOOD, WARN, CRIT = "#0a7d1c", "#b37400", "#c62f30"


# ----------------------------------------------------------------- content
@dataclass
class Flag:
    severity: str      # High | Medium | Standard
    title: str
    detail: str
    question: str


@dataclass
class MemoContext:
    project: str
    sector: str
    country: str
    target_status: str
    hurdle: float
    result: LBOResult
    mc: dict | None = None
    mc_irr: np.ndarray | None = None
    tornado: pd.DataFrame | None = None
    scenarios: pd.DataFrame | None = None
    max_entry: float | None = None
    comps: pd.DataFrame | None = None
    synthetic: bool = True
    generated: dt.date = field(default_factory=dt.date.today)


def _pct(x: float, d: int = 1) -> str:
    return "n/a" if x is None or x != x else f"{x * 100:.{d}f}%"


def _eur(x: float) -> str:
    return "n/a" if x is None or x != x else f"EUR {x:,.1f}m"


def gain_shares(r: LBOResult) -> dict:
    b = r.bridge.set_index("Driver")["EUR m"]
    gain = r.exit_equity - r.entry_equity
    if gain <= 0:
        return {}
    return {"growth": b["EBITDA growth"] / gain, "multiple": b["Multiple change"] / gain,
            "deleveraging": b["Debt paydown & cash"] / gain, "fees": -b["Fees"] / gain, "gain": gain}


def risk_flags(c: MemoContext) -> list[Flag]:
    p, r, f = c.result.inputs, c.result, []
    proj = r.projection
    min_cover = float(proj["Interest cover (EBITDA / interest)"].min(skipna=True)) if proj[
        "Interest cover (EBITDA / interest)"].notna().any() else float("inf")
    shares = gain_shares(r)

    if r.irr < c.hurdle:
        f.append(Flag("High", "Base case misses the hurdle",
                      f"Base IRR {_pct(r.irr)} vs {_pct(c.hurdle, 0)} hurdle.",
                      "Which assumptions would management and lenders support that close the gap, "
                      "and what entry price makes the case work?"))
    if p.debt_multiple > 5.0:
        f.append(Flag("High", "Aggressive leverage", f"{p.debt_multiple:.1f}x EBITDA senior debt.",
                      "Confirm debt capacity with lenders and covenant headroom in the downside case."))
    elif p.debt_multiple > 4.0:
        f.append(Flag("Medium", "Elevated leverage", f"{p.debt_multiple:.1f}x EBITDA senior debt.",
                      "Test covenant headroom under the downside case."))
    if min_cover < 2.0:
        f.append(Flag("High", "Thin interest cover", f"Minimum EBITDA / interest {min_cover:.1f}x.",
                      "How sensitive is cover to a 200 bp rate rise, and is hedging in place?"))
    elif min_cover < 3.0:
        f.append(Flag("Medium", "Moderate interest cover", f"Minimum EBITDA / interest {min_cover:.1f}x.",
                      "Assess the case for rate hedging."))
    if any("negative" in w for w in r.warnings):
        f.append(Flag("High", "Funding shortfall", "Cash turns negative in the plan.",
                      "Size a revolving facility and test liquidity month by month."))
    dm = p.exit_margin - p.ebitda_margin
    if dm > 0.04:
        f.append(Flag("High", "Large margin expansion", f"+{dm * 1e4:.0f} bp EBITDA margin by exit.",
                      "Identify the specific cost and pricing levers, their owners and timing."))
    elif dm > 0.02:
        f.append(Flag("Medium", "Margin expansion assumed", f"+{dm * 1e4:.0f} bp EBITDA margin by exit.",
                      "Which levers deliver the margin uplift, and what has the company achieved before?"))
    if p.revenue_growth > 0.15:
        f.append(Flag("High", "Very high growth", f"{_pct(p.revenue_growth)} revenue growth a year.",
                      "Reconcile with market growth, pipeline and capacity."))
    elif p.revenue_growth > 0.10:
        f.append(Flag("Medium", "High growth", f"{_pct(p.revenue_growth)} revenue growth a year.",
                      "Reconcile with market growth and historical performance."))
    if p.exit_multiple > p.entry_multiple:
        sev = "High" if shares.get("multiple", 0) > 0.30 else "Medium"
        f.append(Flag(sev, "Return relies on re-rating",
                      f"Exit {p.exit_multiple:.1f}x vs entry {p.entry_multiple:.1f}x; multiple change is "
                      f"{_pct(shares.get('multiple', 0), 0)} of the equity gain.",
                      "What supports a higher exit multiple: scale, mix or a buyer universe?"))
    if c.mc:
        if c.mc["prob_loss"] > 0.20:
            f.append(Flag("High", "Material loss probability",
                          f"{_pct(c.mc['prob_loss'], 0)} of simulated paths lose money.",
                          "Which downside protections (structure, price, earn-out) are available?"))
        elif c.mc["prob_loss"] > 0.10:
            f.append(Flag("Medium", "Meaningful loss probability",
                          f"{_pct(c.mc['prob_loss'], 0)} of simulated paths lose money.",
                          "Stress the downside drivers in diligence."))
    if c.comps is not None and c.comps["pm_abn_oroa_post"].notna().sum() >= 5:
        share = float((c.comps["pm_abn_oroa_post"].dropna() > 0).mean())
        if share < 0.45:
            f.append(Flag("Medium", "Weak historical base rate",
                          f"Only {_pct(share, 0)} of comparable acquirers beat matched peers after the deal.",
                          "What makes this deal different from comparable Nordic transactions?"))
    f += [
        Flag("Standard", "Quality of earnings", "Normalise EBITDA for one-offs and owner costs.",
             "Commission a QoE review; reconcile EBITDA to cash conversion."),
        Flag("Standard", "Working capital", "NWC assumption drives cash generation.",
             "Analyse monthly NWC seasonality and the normalised peg."),
        Flag("Standard", "Customer concentration", "Revenue quality is not modelled.",
             "Top-10 customer share, churn and contract terms."),
        Flag("Standard", "Management", "Plan depends on execution.",
             "Assess management depth, incentives and retention."),
    ]
    return f


def recommendation(c: MemoContext, flags: list[Flag]) -> tuple[str, str, str]:
    r = c.result
    high = [x for x in flags if x.severity == "High"]
    prob = c.mc["prob_hurdle"] if c.mc else None
    price = (f" Maximum entry multiple for a {_pct(c.hurdle, 0)} IRR is {c.max_entry:.1f}x."
             if c.max_entry else "")
    if r.irr >= c.hurdle and (prob is None or prob >= 0.5) and not high:
        return ("PROCEED TO DUE DILIGENCE", GOOD,
                f"Base case clears the hurdle ({_pct(r.irr)} IRR, {r.moic:.2f}x)"
                + (f" and {_pct(prob, 0)} of simulated paths do" if prob is not None else "")
                + "; no high-severity flags." + price)
    if r.irr >= c.hurdle - 0.03 or (prob is not None and prob >= 0.35):
        return ("PROCEED WITH CONDITIONS", WARN,
                f"Base IRR {_pct(r.irr)} is close to the {_pct(c.hurdle, 0)} hurdle"
                + (f" ({_pct(prob, 0)} of paths clear it)" if prob is not None else "")
                + f"; {len(high)} high-severity flag(s) to resolve." + price)
    return ("DO NOT PROCEED AT CURRENT PRICE", CRIT,
            f"Base IRR {_pct(r.irr)} is well below the {_pct(c.hurdle, 0)} hurdle"
            + (f" and only {_pct(prob, 0)} of paths clear it" if prob is not None else "") + "." + price)


def investment_case(c: MemoContext) -> list[str]:
    p, r = c.result.inputs, c.result
    proj = r.projection
    ebitda0 = p.revenue * p.ebitda_margin
    debt_share = r.entry_debt / (r.entry_debt + r.entry_equity)
    txt = [
        f"The case acquires a {c.target_status.lower()} {c.sector} business in "
        f"{COUNTRY.get(c.country, c.country)} with {_eur(p.revenue)} revenue and a "
        f"{_pct(p.ebitda_margin)} EBITDA margin ({_eur(ebitda0)} EBITDA) at {p.entry_multiple:.1f}x "
        f"EBITDA, an enterprise value of {_eur(r.entry_ev)}. It is financed with {p.debt_multiple:.1f}x "
        f"senior debt ({_pct(debt_share, 0)} of sources) and {_eur(r.entry_equity)} of sponsor equity.",
        f"Over {p.years} years the plan grows revenue {_pct(p.revenue_growth)} a year and moves the margin "
        f"to {_pct(p.exit_margin)}, for exit EBITDA of {_eur(float(proj['EBITDA'].iloc[-1]))}. "
        f"At {p.exit_multiple:.1f}x exit this returns {r.moic:.2f}x MOIC and {_pct(r.irr)} IRR.",
    ]
    s = gain_shares(r)
    if s:
        txt.append(f"Of the {_eur(s['gain'])} equity gain, EBITDA growth contributes {_pct(s['growth'], 0)}, "
                   f"multiple change {_pct(s['multiple'], 0)} and debt paydown and cash build-up "
                   f"{_pct(s['deleveraging'], 0)}; transaction fees absorb {_pct(s['fees'], 0)}.")
    if c.mc:
        m = c.mc
        txt.append(f"Across {m['n']:,} simulated paths the median IRR is {_pct(m['p50'])} with a 10-90% range "
                   f"of {_pct(m['p10'])} to {_pct(m['p90'])}. {_pct(m['prob_hurdle'], 0)} of paths clear the "
                   f"{_pct(c.hurdle, 0)} hurdle and {_pct(m['prob_loss'])} return less than invested capital.")
    if c.max_entry:
        gap = c.max_entry - p.entry_multiple
        if gap >= 0:
            txt.append(f"Price discipline: in the base case the entry multiple can rise to {c.max_entry:.1f}x "
                       f"({gap:+.1f}x vs the {p.entry_multiple:.1f}x assumed) before the IRR falls below the hurdle.")
        else:
            txt.append(f"Price discipline: the base case reaches the hurdle only at an entry multiple of "
                       f"{c.max_entry:.1f}x or below ({gap:+.1f}x vs the {p.entry_multiple:.1f}x assumed).")
    elif c.max_entry is None:
        txt.append("Price discipline: no entry multiple of 1.0x or above reaches the hurdle in the base case.")
    return txt


# ----------------------------------------------------------------- charts
def _style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=RULE, linewidth=0.6)
    ax.set_axisbelow(True)


def _png(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def chart_bridge(r: LBOResult) -> io.BytesIO:
    b = r.bridge
    labels = ["Entry\nequity", "EBITDA\ngrowth", "Multiple\nchange", "Debt paydown\n& cash", "Fees", "Exit\nequity"]
    vals = b["EUR m"].tolist()
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    run = 0.0
    for i, v in enumerate(vals):
        if i == 0 or i == len(vals) - 1:
            ax.bar(i, v, color="#8a94a3", width=0.62)
            top = v
            run = v if i == 0 else run
        else:
            bottom = run if v >= 0 else run + v
            ax.bar(i, abs(v), bottom=bottom, color=BLUE if v >= 0 else RED, width=0.62)
            run += v
            top = max(run, run - v)
        ax.text(i, top + max(vals) * 0.02, f"{v:,.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(vals)), labels, fontsize=7.5)
    ax.set_ylabel("EUR m", fontsize=8, color=INK2)
    ax.set_ylim(min(0, min(vals)) * 1.15, max(vals) * 1.18)
    _style_axes(ax)
    return _png(fig)


def chart_irr_hist(irr: np.ndarray, hurdle: float, base: float) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(6.2, 2.3))
    x = np.clip(irr, -0.5, 1.0) * 100
    bins = np.linspace(x.min(), x.max(), 45)
    counts, edges = np.histogram(x, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    width = (edges[1] - edges[0]) * 0.92
    ax.bar(centers, counts, width=width, color=[BLUE if c >= hurdle * 100 else RED for c in centers])
    ax.axvline(hurdle * 100, color=INK, linewidth=1, linestyle="--")
    ax.text(hurdle * 100, counts.max() * 1.02, f" hurdle {hurdle * 100:.0f}%", fontsize=7.5, color=INK, va="bottom")
    ax.axvline(base * 100, color=INK2, linewidth=1)
    ax.text(base * 100, counts.max() * 0.88, f"base {base * 100:.1f}% ", fontsize=7.5, color=INK2, ha="right")
    ax.set_xlabel("IRR (%)", fontsize=8, color=INK2)
    ax.set_ylabel("Paths", fontsize=8, color=INK2)
    _style_axes(ax)
    return _png(fig)


def chart_tornado(t: pd.DataFrame) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(6.2, 2.4))
    base = float(t["base"].iloc[0]) * 100
    y = np.arange(len(t))
    ax.barh(y, (t["downside_irr"] * 100 - base), left=base, color=RED, height=0.55)
    ax.barh(y, (t["upside_irr"] * 100 - base), left=base, color=BLUE, height=0.55)
    ax.axvline(base, color=INK, linewidth=1)
    ax.set_yticks(y, t["driver"], fontsize=8)
    for i, row in t.iterrows():
        ax.text(row["downside_irr"] * 100, i, f"{row['downside_irr'] * 100:.1f}% ", ha="right", va="center",
                fontsize=7, color=INK2)
        ax.text(row["upside_irr"] * 100, i, f" {row['upside_irr'] * 100:.1f}%", ha="left", va="center",
                fontsize=7, color=INK2)
    ax.set_xlabel("IRR (%)", fontsize=8, color=INK2)
    lo, hi = t["downside_irr"].min() * 100, t["upside_irr"].max() * 100
    pad = (hi - lo) * 0.18
    ax.set_xlim(lo - pad, hi + pad)
    _style_axes(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=RULE, linewidth=0.6)
    return _png(fig)


# ----------------------------------------------------------------- PDF
_MAP = str.maketrans({"−": "-", "≥": ">=", "≤": "<=", "→": "->", " ": " ",
                      " ": " ", "‑": "-"})


def _t(s) -> str:
    """Escape for reportlab markup and keep to characters Helvetica can draw."""
    s = escape(str(s)).translate(_MAP)
    return s.encode("cp1252", "replace").decode("cp1252")


def _styles():
    base = dict(fontName="Helvetica", textColor=colors.HexColor(INK), alignment=TA_LEFT)
    return {
        "eyebrow": ParagraphStyle("eyebrow", fontSize=7.5, leading=10, textColor=colors.HexColor(INK2),
                                  fontName="Helvetica"),
        "title": ParagraphStyle("title", fontSize=20, leading=24, fontName="Helvetica-Bold",
                                textColor=colors.HexColor(INK)),
        "sub": ParagraphStyle("sub", fontSize=9.5, leading=13, textColor=colors.HexColor(INK2), fontName="Helvetica"),
        "h2": ParagraphStyle("h2", fontSize=10.5, leading=14, fontName="Helvetica-Bold", spaceBefore=8, spaceAfter=4,
                             textColor=colors.HexColor(ACCENT)),
        "body": ParagraphStyle("body", fontSize=9, leading=12.6, spaceAfter=5, **base),
        "small": ParagraphStyle("small", fontSize=7.5, leading=10, textColor=colors.HexColor(INK2), fontName="Helvetica"),
        "cell": ParagraphStyle("cell", fontSize=7.8, leading=10, **base),
        "cellb": ParagraphStyle("cellb", fontSize=7.8, leading=10, fontName="Helvetica-Bold",
                                textColor=colors.HexColor(INK)),
        "rec": ParagraphStyle("rec", fontSize=12, leading=15, fontName="Helvetica-Bold"),
        "kpil": ParagraphStyle("kpil", fontSize=6.8, leading=9, textColor=colors.HexColor(INK2), fontName="Helvetica"),
        "kpiv": ParagraphStyle("kpiv", fontSize=13, leading=16, fontName="Helvetica-Bold",
                               textColor=colors.HexColor(INK)),
    }


def _table(data, widths, header=True, zebra=False, align_right_from=1):
    t = Table(data, colWidths=widths, hAlign="LEFT")
    st = [("FONT", (0, 0), (-1, -1), "Helvetica", 7.8),
          ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(INK)),
          ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(RULE)),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if align_right_from is not None:
        st.append(("ALIGN", (align_right_from, 0), (-1, -1), "RIGHT"))
    if header:
        st += [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7.2),
               ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(INK2)),
               ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(INK))]
    t.setStyle(TableStyle(st))
    return t


def _heat_color(v: float, hurdle: float, span: float) -> colors.Color:
    if v != v:
        return colors.white
    a = max(-1.0, min(1.0, (v - hurdle) / span))
    if a >= 0:   # towards light blue
        r, g, b = 1 - 0.75 * a * (1 - 0x84 / 255), 1 - 0.75 * a * (1 - 0xb9 / 255), 1 - 0.75 * a * (1 - 0xf3 / 255)
    else:        # towards light red
        a = -a
        r, g, b = 1 - 0.75 * a * (1 - 0xf3 / 255), 1 - 0.75 * a * (1 - 0x9a / 255), 1 - 0.75 * a * (1 - 0x9a / 255)
    return colors.Color(r, g, b)


def build_pdf(c: MemoContext) -> bytes:
    S = _styles()
    p, r = c.result.inputs, c.result
    flags = risk_flags(c)
    label, col, why = recommendation(c, flags)
    buf = io.BytesIO()
    W = A4[0] - 36 * mm

    def deco(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(colors.HexColor(ACCENT))
        canvas.rect(0, A4[1] - 6 * mm, A4[0], 6 * mm, stroke=0, fill=1)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 7.5)
        canvas.drawString(18 * mm, A4[1] - 4.1 * mm, "NORDIQ  |  INVESTMENT COMMITTEE MEMO")
        canvas.setFont("Helvetica", 7.5)
        canvas.drawRightString(A4[0] - 18 * mm, A4[1] - 4.1 * mm,
                               _t(f"Project {c.project}  |  Preliminary - for discussion"))
        canvas.setFillColor(colors.HexColor(INK2))
        canvas.setFont("Helvetica", 6.8)
        line1 = ("Generated by NORDIQ on " + c.generated.isoformat()
                 + ". Deterministic calculations; no AI-generated figures.")
        line2 = ("Illustrative only, not investment advice."
                 + (" Historical comparables use the synthetic demo dataset." if c.synthetic else ""))
        canvas.drawString(18 * mm, 11.5 * mm, _t(line1))
        canvas.drawString(18 * mm, 8.5 * mm, _t(line2))
        canvas.drawRightString(A4[0] - 18 * mm, 8.5 * mm, f"{doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=14 * mm, bottomMargin=16 * mm,
                            title=f"IC memo - Project {c.project}", author="NORDIQ")
    E = []
    E.append(Paragraph(_t(f"{c.sector.upper()}  |  {COUNTRY.get(c.country, c.country).upper()}  |  "
                          f"{c.target_status.upper()} TARGET  |  {c.generated.strftime('%d %B %Y').upper()}"), S["eyebrow"]))
    E.append(Spacer(1, 3))
    E.append(Paragraph(_t(f"Project {c.project}"), S["title"]))
    E.append(Paragraph(_t(f"Leveraged acquisition at {p.entry_multiple:.1f}x EBITDA - {_eur(r.entry_ev)} "
                          f"enterprise value, {p.years}-year hold"), S["sub"]))
    E.append(Spacer(1, 8))

    rec = Table([[Paragraph(f'<font color="{col}">{_t(label)}</font>', S["rec"])],
                 [Paragraph(_t(why), S["body"])]], colWidths=[W])
    rec.setStyle(TableStyle([("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(col)),
                             ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f6f7f9")),
                             ("LEFTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, 0), 7),
                             ("BOTTOMPADDING", (0, -1), (-1, -1), 4)]))
    E.append(rec)
    E.append(Spacer(1, 8))

    kpis = [("Entry EV", _eur(r.entry_ev)), ("Sponsor equity", _eur(r.entry_equity)),
            ("Senior debt", f"{p.debt_multiple:.1f}x EBITDA"), ("Exit equity", _eur(r.exit_equity)),
            ("Base IRR", _pct(r.irr)), ("MOIC", f"{r.moic:.2f}x"),
            (f"P(IRR >= {c.hurdle * 100:.0f}%)", _pct(c.mc["prob_hurdle"], 0) if c.mc else "n/a"),
            ("Max entry @ hurdle", f"{c.max_entry:.1f}x" if c.max_entry else "n/a")]
    cells = [[Paragraph(_t(k.upper()), S["kpil"]), Paragraph(_t(v), S["kpiv"])] for k, v in kpis]
    grid = [[cells[i][0] for i in range(4)], [cells[i][1] for i in range(4)],
            [cells[i][0] for i in range(4, 8)], [cells[i][1] for i in range(4, 8)]]
    kt = Table(grid, colWidths=[W / 4] * 4)
    kt.setStyle(TableStyle([("LINEBELOW", (0, 1), (-1, 1), 0.4, colors.HexColor(RULE)),
                            ("LINEBELOW", (0, 3), (-1, 3), 0.4, colors.HexColor(RULE)),
                            ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 1), (-1, 1), 6),
                            ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    E.append(kt)

    E.append(Paragraph("Investment case", S["h2"]))
    for para in investment_case(c):
        E.append(Paragraph(_t(para), S["body"]))
    E.append(Paragraph("Equity value creation (EUR m)", S["h2"]))
    E.append(Image(chart_bridge(r), width=W, height=W * 2.5 / 6.2))

    # ---- page 2: returns and risk
    E.append(PageBreak())
    E.append(Paragraph("Returns under alternative cases", S["h2"]))
    if c.scenarios is not None:
        rows = [["Case", "Revenue growth", "Exit margin", "Exit multiple", "Exit equity", "MOIC", "IRR"]]
        for _, s in c.scenarios.iterrows():
            rows.append([s["Case"], _pct(s["Revenue growth"]), _pct(s["Exit margin"]), f"{s['Exit multiple']:.1f}x",
                         _eur(s["Exit equity"]), f"{s['MOIC']:.2f}x", _pct(s["IRR"])])
        E.append(_table(rows, [W * 0.16] + [W * 0.14] * 6))
        E.append(Paragraph("Downside: growth -3 pp, exit margin -1 pp, exit multiple -1.0x. Upside: the reverse.",
                           S["small"]))
    if c.mc_irr is not None and c.mc:
        E.append(Paragraph(_t(f"Simulated IRR distribution ({c.mc['n']:,} paths)"), S["h2"]))
        E.append(Image(chart_irr_hist(c.mc_irr, c.hurdle, r.irr), width=W, height=W * 2.3 / 6.2))
        E.append(Paragraph(_t(f"P10 {_pct(c.mc['p10'])}  |  P50 {_pct(c.mc['p50'])}  |  P90 {_pct(c.mc['p90'])}  |  "
                              f"probability of loss {_pct(c.mc['prob_loss'], 1)}. Shocks to revenue growth, exit margin, "
                              "exit multiple and interest rate; growth and exit multiple positively correlated."),
                           S["small"]))
    if c.tornado is not None:
        E.append(Paragraph("What moves the IRR (one driver at a time)", S["h2"]))
        E.append(Image(chart_tornado(c.tornado), width=W, height=W * 2.4 / 6.2))

    g = sensitivity(p, "entry_multiple", [round(p.entry_multiple + d, 2) for d in (-1, -0.5, 0, 0.5, 1)],
                    "exit_multiple", [round(max(p.exit_multiple + d, 0.5), 2) for d in (-1.5, -0.75, 0, 0.75, 1.5)])
    rows = [["Exit \\ Entry"] + [f"{v:.2f}x" for v in g.columns]]
    for idx, row in g.iterrows():
        rows.append([f"{idx:.2f}x"] + [_pct(v) for v in row.values])
    st = _table(rows, [W * 0.2] + [W * 0.16] * 5)
    span = max(np.nanmax(np.abs(g.values.astype(float) - c.hurdle)), 0.01)
    cmds = []
    for i, (_, row) in enumerate(g.iterrows(), start=1):
        for j, v in enumerate(row.values, start=1):
            cmds.append(("BACKGROUND", (j, i), (j, i), _heat_color(float(v), c.hurdle, span)))
    cmds.append(("BOX", (3, 3), (3, 3), 1.2, colors.HexColor(INK)))
    st.setStyle(TableStyle(cmds))
    E.append(KeepTogether([Paragraph("IRR sensitivity: entry vs exit multiple", S["h2"]), st,
                           Paragraph(_t(f"Blue above, red below the {c.hurdle * 100:.0f}% hurdle; outlined cell is the "
                                        "base case."), S["small"])]))

    # ---- page 3: evidence, risks, assumptions
    E.append(PageBreak())
    E.append(Paragraph("Historical evidence: comparable Nordic acquisitions", S["h2"]))
    if c.comps is not None and len(c.comps):
        cc = c.comps
        pm = cc["pm_abn_oroa_post"].dropna()
        post = cc["ia_oroa_post"].dropna()
        E.append(Paragraph(_t(
            f"The {len(cc)} most similar deals in the database (sector, size, relative size, acquirer country, "
            f"target type): median post-deal industry-adjusted OROA {_pct(post.median()) if len(post) else 'n/a'}; "
            f"{_pct((pm > 0).mean(), 0) if len(pm) else 'n/a'} of acquirers beat performance-matched peers "
            f"(median {_pct(pm.median()) if len(pm) else 'n/a'}). These are acquirer-level outcomes, not "
            "transaction multiples."), S["body"]))
        rows = [["Year", "Acquirer", "Target", "Ctry", "EUR m", "Rel. size", "Post IA-OROA", "PM abn."]]
        for _, d in cc.head(10).iterrows():
            rows.append([str(int(d["year"])) if d["year"] == d["year"] else "",
                         Paragraph(_t(str(d["acquirer"])[:30]), S["cell"]),
                         Paragraph(_t(str(d["target"])[:26]), S["cell"]), str(d["acquirer_country"]),
                         f"{d['deal_value_eur_m']:,.0f}", _pct(d["rel_size"], 0),
                         _pct(d["ia_oroa_post"]), _pct(d["pm_abn_oroa_post"])])
        E.append(_table(rows, [W * 0.07, W * 0.25, W * 0.22, W * 0.06, W * 0.09, W * 0.09, W * 0.11, W * 0.11],
                        align_right_from=4))
        if c.synthetic:
            E.append(Paragraph("Demo mode: comparables are synthetic records with invented names.", S["small"]))

    E.append(Paragraph("Key risks and due-diligence questions", S["h2"]))
    rows = [["Severity", "Issue", "Evidence", "Question for diligence"]]
    sev_col = {"High": CRIT, "Medium": WARN, "Standard": INK2}
    for fl in flags:
        rows.append([Paragraph(f'<font color="{sev_col[fl.severity]}"><b>{_t(fl.severity)}</b></font>', S["cell"]),
                     Paragraph(_t(fl.title), S["cellb"]), Paragraph(_t(fl.detail), S["cell"]),
                     Paragraph(_t(fl.question), S["cell"])])
    E.append(_table(rows, [W * 0.11, W * 0.22, W * 0.28, W * 0.39], align_right_from=None))

    E.append(Paragraph("Assumptions and method", S["h2"]))
    assum = (f"LTM revenue {_eur(p.revenue)}; entry margin {_pct(p.ebitda_margin)}, exit margin {_pct(p.exit_margin)}; "
             f"growth {_pct(p.revenue_growth)} p.a.; entry {p.entry_multiple:.2f}x, exit {p.exit_multiple:.2f}x; "
             f"senior debt {p.debt_multiple:.2f}x at {_pct(p.interest_rate)}; amortisation {_pct(p.amortisation, 0)} p.a.; "
             f"cash sweep {_pct(p.cash_sweep, 0)}; tax {_pct(p.tax_rate, 0)}; D&A {_pct(p.da_pct)}, capex {_pct(p.capex_pct)} "
             f"of revenue; NWC {_pct(p.nwc_pct, 0)} of incremental revenue; fees {_pct(p.fees_pct)} of EV.")
    E.append(Paragraph(_t(assum), S["body"]))
    E.append(Paragraph(_t(
        "Annual model; interest on opening debt; no interest on cash; tax on positive EBT without loss carry-forward; "
        "exit equity floored at zero; no dividends or recaps. Historical outcomes from NORDIQ's deal database: "
        "IA-OROA is EBITDA over lagged total assets minus the industry median; PM abnormal OROA subtracts "
        "performance-matched peers (Barber and Lyon, 1996)."), S["small"]))
    doc.build(E, onFirstPage=deco, onLaterPages=deco)
    return buf.getvalue()
