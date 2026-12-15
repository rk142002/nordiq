from dataclasses import replace

import numpy as np
import pytest

from engine.lbo import LBOInputs, run_lbo
from engine.montecarlo import (MCSettings, max_entry_multiple, scenarios, simulate,
                               summarise, tornado)

ZERO = MCSettings(n=50, growth_sd=0, margin_sd=0, exit_multiple_sd=0, rate_sd=0)


@pytest.mark.parametrize("p", [
    LBOInputs(),
    replace(LBOInputs(), cash_sweep=1.0, debt_multiple=5.0, revenue_growth=0.12),
    replace(LBOInputs(), revenue_growth=-0.08, exit_multiple=4.0, debt_multiple=5.5),  # stressed
])
def test_zero_volatility_reproduces_deterministic_model(p):
    sim = simulate(p, ZERO)
    det = run_lbo(p)
    assert np.allclose(sim["exit_equity"], det.exit_equity, atol=1e-9)
    assert np.allclose(sim["irr"], det.irr, atol=1e-7)


def test_simulation_is_reproducible_and_sensible():
    a = simulate(LBOInputs(), MCSettings(n=4000, seed=1))
    b = simulate(LBOInputs(), MCSettings(n=4000, seed=1))
    assert a.equals(b)
    s = summarise(a, hurdle=0.20)
    assert s["p10"] < s["p50"] < s["p90"]
    assert 0 <= s["prob_hurdle"] <= 1 and 0 <= s["prob_loss"] <= 1
    # Median IRR close to the deterministic case when shocks are symmetric.
    assert abs(s["p50"] - run_lbo(LBOInputs()).irr) < 0.02


def test_more_uncertainty_widens_distribution():
    narrow = summarise(simulate(LBOInputs(), MCSettings(n=4000, exit_multiple_sd=0.3)), 0.2)
    wide = summarise(simulate(LBOInputs(), MCSettings(n=4000, exit_multiple_sd=2.0)), 0.2)
    assert (wide["p90"] - wide["p10"]) > (narrow["p90"] - narrow["p10"])


def test_tornado_brackets_base_case():
    t = tornado(LBOInputs())
    base = run_lbo(LBOInputs()).irr
    assert (t["downside_irr"] <= base + 1e-12).all() and (t["upside_irr"] >= base - 1e-12).all()
    assert t["range"].is_monotonic_increasing


def test_max_entry_multiple_hits_target():
    p = LBOInputs()
    m = max_entry_multiple(p, 0.20)
    assert m is not None
    assert run_lbo(replace(p, entry_multiple=m)).irr == pytest.approx(0.20, abs=2e-4)
    assert max_entry_multiple(p, 5.0) is None          # unreachable target


def test_scenarios_are_ordered():
    s = scenarios(LBOInputs()).set_index("Case")
    assert s.loc["Downside", "IRR"] < s.loc["Base", "IRR"] < s.loc["Upside", "IRR"]
