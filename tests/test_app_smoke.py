"""Smoke test: every page renders without an exception on the demo data."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = ["views/overview.py", "views/screener.py", "views/performance.py", "views/deal_lab.py"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    at.switch_page(page).run()
    assert not at.exception, [e.message for e in at.exception]


def _thesis_format_file(path):
    """Write the demo data with thesis (frozen run A) column names, as a stand-in private file."""
    import pandas as pd
    d = pd.read_csv(Path(APP).parent / "data" / "demo" / "nordiq_demo_deals.csv")
    out = pd.DataFrame({
        "deal_id": d["deal_id"], "cluster_id": d["cluster_id"], "year": d["year"],
        "ann_date": d["announce_date"], "eff_date": d["completion_date"],
        "market": d["acquirer_country"].map({"FI": "Finland", "SE": "Sweden", "NO": "Norway", "DK": "Denmark"}),
        "sector": d["sector"], "Deal Value (EUR mil)": d["deal_value_eur_m"], "rel_size": d["rel_size"],
        "rpr": d["rpr"], "car_m5_p1": d["car_m5_p1"], "ia_roa_pre": d["ia_oroa_pre"],
        "ia_roa_post": d["ia_oroa_post"], "ab_roa_post": d["pm_abn_oroa_post"], "ln_mcap": d["ln_mcap"],
        "leverage": d["leverage"], "mb": d["mtb"], "runup_12m": d["runup"],
        "public_target": (d["target_status"] == "Public").astype(int),
        "subsidiary_target": (d["target_status"] == "Subsidiary").astype(int),
        "stock_only": (d["payment"] == "Stock").astype(int), "mixed_pay": (d["payment"] == "Mixed").astype(int),
        "pay_other_unknown": (d["payment"] == "Other/unknown").astype(int),
        "cross_border": d["cross_border"].astype(int),
    })
    out.to_csv(path, index=False)


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_in_private_mode(page, tmp_path, monkeypatch):
    from engine import data_loader
    from ui import state
    _thesis_format_file(tmp_path / "final_sample.csv")
    monkeypatch.setattr(data_loader, "PRIVATE_DIR", tmp_path)
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["dataset_choice"] = state.PRIVATE
    at.run()
    assert not at.exception, at.exception
    at.switch_page(page).run()
    assert not at.exception, [e.message for e in at.exception]
    if page != "views/deal_lab.py":
        assert any("Private dataset" in m.value for m in at.markdown)
