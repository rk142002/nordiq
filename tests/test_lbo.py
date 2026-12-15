import math
from dataclasses import replace

import pytest

from engine.lbo import LBOInputs, irr, run_lbo, sensitivity

# Zero-friction case: no interest, tax, D&A, NWC or fees, and capex equal to the
# EBITDA margin so free cash flow is zero. Then exit equity = exit EV - entry debt,
# which has a closed form we can check against.
SIMPLE = LBOInputs(revenue=20, ebitda_margin=0.12, exit_margin=0.12, revenue_growth=0.08,
                   entry_multiple=7.0, exit_multiple=8.0, debt_multiple=2.8,
                   interest_rate=0.0, amortisation=0.0, cash_sweep=0.0, tax_rate=0.0,
                   da_pct=0.0, capex_pct=0.12, nwc_pct=0.0, fees_pct=0.0, years=5)


def test_irr_matches_closed_form():
    assert irr([-100, 0, 0, 0, 0, 200]) == pytest.approx(2 ** (1 / 5) - 1, abs=1e-8)
    assert irr([-100, 110]) == pytest.approx(0.10, abs=1e-8)


def test_irr_no_sign_change_is_nan():
    assert math.isnan(irr([100, 50]))


def test_simple_case_closed_form():
    r = run_lbo(SIMPLE)
    ebitda0 = 20 * 0.12
    debt0 = ebitda0 * 2.8                      # 40 % of a 7.0x EV
    equity0 = ebitda0 * 7.0 - debt0
    exit_eq = 20 * 1.08 ** 5 * 0.12 * 8.0 - debt0
    assert r.entry_ev == pytest.approx(16.8)
    assert r.entry_equity == pytest.approx(equity0)
    assert r.exit_equity == pytest.approx(exit_eq)
    assert r.moic == pytest.approx(exit_eq / equity0)
    assert r.moic == pytest.approx(2.132, abs=1e-3)
    assert r.irr == pytest.approx((exit_eq / equity0) ** (1 / 5) - 1, abs=1e-7)
    assert r.irr == pytest.approx(0.1635, abs=1e-3)


def test_no_growth_no_leverage_returns_zero():
    p = replace(SIMPLE, revenue_growth=0.0, exit_multiple=7.0, debt_multiple=0.0)
    r = run_lbo(p)
    assert r.moic == pytest.approx(1.0)
    assert r.irr == pytest.approx(0.0, abs=1e-8)


def test_bridge_sums_to_exit_equity():
    r = run_lbo(LBOInputs())
    parts = r.bridge.set_index("Driver")["EUR m"]
    total = parts.drop("Exit equity").sum()
    assert total == pytest.approx(parts["Exit equity"], abs=1e-9)


def test_sources_equal_uses():
    su = run_lbo(LBOInputs()).sources_uses
    assert su["Sources (EUR m)"].iloc[-1] == pytest.approx(su["Uses (EUR m)"].iloc[-1])


def test_debt_never_negative_and_sweep_reduces_debt():
    with_sweep = run_lbo(replace(LBOInputs(), cash_sweep=1.0))
    no_sweep = run_lbo(replace(LBOInputs(), cash_sweep=0.0))
    assert (with_sweep.projection["Closing debt"] >= -1e-9).all()
    assert with_sweep.projection["Closing debt"].iloc[-1] < no_sweep.projection["Closing debt"].iloc[-1]
    # Cash earns no interest in the model, so sweeping saves interest: lower net debt.
    assert with_sweep.exit_net_debt < no_sweep.exit_net_debt
    assert with_sweep.irr > no_sweep.irr


def test_higher_exit_multiple_raises_irr():
    lo = run_lbo(replace(LBOInputs(), exit_multiple=6.0)).irr
    hi = run_lbo(replace(LBOInputs(), exit_multiple=8.0)).irr
    assert hi > lo


def test_negative_equity_is_floored():
    p = replace(LBOInputs(), debt_multiple=6.5, exit_multiple=2.0, revenue_growth=-0.10)
    r = run_lbo(p)
    assert r.exit_equity == 0.0
    assert r.moic == 0.0
    assert r.irr == -1.0
    assert any("wiped out" in w for w in r.warnings)


def test_excess_leverage_rejected():
    with pytest.raises(ValueError):
        run_lbo(replace(LBOInputs(), debt_multiple=7.0, entry_multiple=7.0, fees_pct=0.0))


def test_sensitivity_grid_shape_and_centre():
    base = LBOInputs()
    g = sensitivity(base, "entry_multiple", [6.0, 7.0, 8.0], "exit_multiple", [6.0, 7.0, 8.0])
    assert g.shape == (3, 3)
    assert g.loc[7.0, 7.0] == pytest.approx(run_lbo(base).irr)
    # Paying more at entry lowers IRR; selling higher raises it.
    assert g.loc[7.0, 6.0] > g.loc[7.0, 8.0]
    assert g.loc[8.0, 7.0] > g.loc[6.0, 7.0]
