import json

import numpy as np
import pandas as pd
import pytest

from engine import analytics, data_loader, validation
from engine.analytics import ScreenFilters


@pytest.fixture(scope="module")
def demo():
    df, meta = data_loader.load_demo()
    return df, meta


def test_demo_loads_and_is_flagged_synthetic(demo):
    df, meta = demo
    assert meta.synthetic and meta.source == "demo"
    assert len(df) >= 300
    assert df["rpr_quintile"].dropna().between(1, 5).all()


def test_demo_passes_validation(demo):
    checks = validation.validate(demo[0])
    assert validation.summary(checks) != "FAIL", [c for c in checks if c.status == "FAIL"]


def test_validation_catches_bad_rows(demo):
    bad = demo[0].copy()
    bad.loc[0, "rpr"] = 1.4
    bad.loc[1, "deal_value_eur_m"] = -5
    bad.loc[2, "deal_id"] = bad.loc[3, "deal_id"]
    status = {c.name: c.status for c in validation.validate(bad)}
    assert status["RPR within (0, 1]"] == "FAIL"
    assert status["Deal value positive"] == "FAIL"
    assert status["Unique deal IDs"] == "FAIL"


def test_validation_flags_missing_required():
    checks = validation.validate(pd.DataFrame({"deal_id": ["a"]}))
    assert validation.summary(checks) == "FAIL"


def test_private_mapping_from_thesis_columns(tmp_path):
    """A file with the thesis (frozen run A) column names maps onto the schema."""
    raw = pd.DataFrame({
        "deal_id": ["1", "2", "3", "4", "5", "6"],
        "cluster_id": ["A", "A", "B", "C", "D", "E"],
        "year": [2010, 2011, 2012, 2013, 2014, 2015],
        "ann_date": ["2010-03-01"] * 6,
        "eff_date": ["2010-06-01"] * 6,
        "market": ["Sweden", "FI", "Norway", "DK", "SE", "Finland"],
        "sector": ["Technology"] * 6,
        "Deal Value (EUR mil)": [10, 20, 30, 40, 50, 60],
        "deal_value": [11, 20, 30, 40, 50, 55],
        "rpr": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "rpr_q": [1, 2, 3, 4, 5, 5],
        "ia_roa_pre": [0.01] * 6, "ia_roa_post": [0.02] * 6, "ab_roa_post": [0.005] * 6,
        "car_m5_p1": [0.01] * 6, "public_target": [1, 0, 0, 0, 0, 0],
        "subsidiary_target": [0, 1, 0, 0, 0, 0], "stock_only": [0, 0, 1, 0, 0, 0],
        "mixed_pay": [1, 0, 0, 0, 0, 0], "pay_other_unknown": [0, 0, 0, 1, 0, 0],
        "cross_border": [1, 0, 1, 0, 1, 0],
    })
    p = tmp_path / "final_sample.csv"
    raw.to_csv(p, index=False)
    df, meta = data_loader.load_private(p)
    assert not meta.synthetic
    assert meta.mapped["deal_value_eur_m"] == "Deal Value (EUR mil)"  # raw, not winsorised
    assert list(df.sort_values("deal_id")["acquirer_country"]) == ["SE", "FI", "NO", "DK", "SE", "FI"]
    by_id = df.set_index("deal_id")
    assert by_id.loc["1", "target_status"] == "Public"
    assert by_id.loc["2", "target_status"] == "Subsidiary"
    assert by_id.loc["3", "target_status"] == "Private"
    assert by_id.loc["3", "payment"] == "Stock"
    assert by_id.loc["4", "payment"] == "Other/unknown"
    assert by_id.loc["5", "payment"] == "Cash"
    assert by_id.loc["1", "rpr_quintile"] == 1     # frozen quintile column is used as-is
    assert bool(by_id.loc["1", "cross_border"]) is True
    assert by_id.loc["1", "chg_ia_oroa"] == pytest.approx(0.01)


def test_screen_filters(demo):
    df = demo[0]
    f = ScreenFilters(years=(2015, 2018), countries=["FI"], cross_border="Domestic")
    out = analytics.screen(df, f)
    assert out["year"].between(2015, 2018).all()
    assert (out["acquirer_country"] == "FI").all()
    assert (out["cross_border"] == False).all()  # noqa: E712
    assert len(analytics.screen(df, ScreenFilters())) == len(df)


def test_comparables_prefers_same_sector(demo):
    df = demo[0]
    comps = analytics.comparables(df, "Technology", "SE", 30.0, k=10)
    assert len(comps) == 10
    assert (comps["sector"] == "Technology").mean() >= 0.8


def test_quintile_profile_counts_add_up(demo):
    df = demo[0]
    prof = analytics.quintile_profile(df, "ia_oroa_post")
    assert prof["n"].sum() == df.dropna(subset=["ia_oroa_post", "rpr_quintile"]).shape[0]
    assert list(prof["rpr_quintile"]) == [1, 2, 3, 4, 5]
    assert (prof["ci_low"] <= prof["mean"]).all()


def test_regression_runs_with_clusters(demo):
    df = demo[0]
    res = analytics.regress(df, "pm_abn_oroa_post", ["rpr", "ia_oroa_pre", "ln_mcap"], year_fe=True)
    assert res.n > 100 and res.clusters > 50
    assert set(res.table["Variable"]).issuperset({"Intercept"})
    assert np.isfinite(res.table["Std. err."]).all()


def test_funnel_is_monotone():
    steps = data_loader.load_funnel()["steps"]
    counts = [s["deals"] for s in steps]
    assert all(a >= b for a, b in zip(counts, counts[1:]))
