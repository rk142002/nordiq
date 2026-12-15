import io
from dataclasses import replace

import pytest

from engine import analytics, data_loader
from engine.lbo import LBOInputs, run_lbo
from engine.memo import MemoContext, build_pdf, recommendation, risk_flags
from engine.montecarlo import MCSettings, max_entry_multiple, scenarios, simulate, summarise, tornado


def _ctx(p=LBOInputs(), hurdle=0.20):
    df, meta = data_loader.load_demo()
    r = run_lbo(p)
    sim = simulate(p, MCSettings(n=3000))
    comps = analytics.comparables(df, "Industrials", "FI", r.entry_ev, None, "Private", k=12)
    return MemoContext(project="Aurora", sector="Industrials", country="FI", target_status="Private",
                       hurdle=hurdle, result=r, mc=summarise(sim, hurdle), mc_irr=sim["irr"].values,
                       tornado=tornado(p), scenarios=scenarios(p), max_entry=max_entry_multiple(p, hurdle),
                       comps=comps, synthetic=meta.synthetic)


def test_pdf_builds_and_contains_key_numbers():
    pypdf = pytest.importorskip("pypdf")
    c = _ctx()
    pdf = build_pdf(c)
    assert pdf[:4] == b"%PDF"
    reader = pypdf.PdfReader(io.BytesIO(pdf))
    assert len(reader.pages) >= 3
    text = " ".join(pg.extract_text() for pg in reader.pages)
    assert "Project Aurora" in text
    assert f"{c.result.irr * 100:.1f}%" in text          # base IRR printed as computed
    assert f"{c.result.moic:.2f}x" in text
    assert "synthetic" in text.lower()                   # demo comparables are labelled


def test_recommendation_tracks_returns():
    good = _ctx(replace(LBOInputs(), entry_multiple=5.5, debt_multiple=3.0), hurdle=0.15)
    bad = _ctx(replace(LBOInputs(), entry_multiple=11.0), hurdle=0.25)
    assert recommendation(good, risk_flags(good))[0] == "PROCEED TO DUE DILIGENCE"
    assert recommendation(bad, risk_flags(bad))[0] == "DO NOT PROCEED AT CURRENT PRICE"


def test_flags_fire_on_aggressive_case():
    c = _ctx(replace(LBOInputs(), debt_multiple=5.5, exit_multiple=9.0, exit_margin=0.18, revenue_growth=0.16))
    titles = {f.title for f in risk_flags(c)}
    assert {"Aggressive leverage", "Large margin expansion", "Very high growth", "Return relies on re-rating"} <= titles
