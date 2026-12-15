"""Return risk for the Deal Lab: Monte Carlo simulation, tornado and price solver.

The simulation is a vectorised copy of engine.lbo.run_lbo, path by path. With every
volatility set to zero it reproduces the deterministic case exactly (tested).
Uncertain drivers per path: revenue growth, exit-year EBITDA margin, exit multiple and
interest rate. Growth and the exit multiple can be correlated (good years re-rate).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .lbo import LBOInputs, run_lbo


@dataclass(frozen=True)
class MCSettings:
    n: int = 10_000
    growth_sd: float = 0.03          # absolute, on annual revenue growth
    margin_sd: float = 0.01          # absolute, on exit-year EBITDA margin
    exit_multiple_sd: float = 1.0    # turns of EBITDA
    rate_sd: float = 0.01            # absolute, on the interest rate
    rho_growth_multiple: float = 0.3
    seed: int = 7


def simulate(p: LBOInputs, s: MCSettings = MCSettings()) -> pd.DataFrame:
    rng = np.random.default_rng(s.seed)
    n = int(s.n)
    z1 = rng.standard_normal(n)
    z2 = s.rho_growth_multiple * z1 + np.sqrt(max(1 - s.rho_growth_multiple ** 2, 0.0)) * rng.standard_normal(n)
    growth = p.revenue_growth + s.growth_sd * z1
    exit_mult = np.clip(p.exit_multiple + s.exit_multiple_sd * z2, 0.5, None)
    exit_margin = np.clip(p.exit_margin + s.margin_sd * rng.standard_normal(n), -0.5, 0.9)
    rate = np.clip(p.interest_rate + s.rate_sd * rng.standard_normal(n), 0.0, None)

    ebitda0 = p.revenue * p.ebitda_margin
    entry_ev = ebitda0 * p.entry_multiple
    fees = entry_ev * p.fees_pct
    debt0 = min(ebitda0 * p.debt_multiple, entry_ev)
    equity0 = entry_ev + fees - debt0
    if equity0 <= 0:
        raise ValueError("Sponsor equity is zero or negative; reduce leverage")

    rev_prev = np.full(n, p.revenue)
    debt = np.full(n, debt0)
    cash = np.zeros(n)
    min_cover = np.full(n, np.inf)
    ebitda = np.zeros(n)
    for t in range(1, p.years + 1):
        rev = rev_prev * (1 + growth)
        margin = p.ebitda_margin + (exit_margin - p.ebitda_margin) * t / p.years
        ebitda = rev * margin
        da = rev * p.da_pct
        interest = debt * rate
        ebt = ebitda - da - interest
        ni = ebt - np.maximum(ebt, 0.0) * p.tax_rate
        fcf = ni + da - rev * p.capex_pct - (rev - rev_prev) * p.nwc_pct
        mandatory = np.minimum(debt0 * p.amortisation, debt)
        after = fcf - mandatory
        sweep = np.minimum(np.maximum(after, 0.0) * p.cash_sweep, debt - mandatory)
        cash = cash + after - sweep
        debt = debt - mandatory - sweep
        with np.errstate(divide="ignore", invalid="ignore"):
            cover = np.where(interest > 0, ebitda / interest, np.inf)
        min_cover = np.minimum(min_cover, cover)
        rev_prev = rev

    exit_ev = ebitda * exit_mult
    exit_equity = np.maximum(exit_ev - (debt - cash), 0.0)
    moic = exit_equity / equity0
    irr = np.where(moic > 0, np.power(np.maximum(moic, 1e-300), 1.0 / p.years) - 1.0, -1.0)
    return pd.DataFrame({
        "revenue_growth": growth, "exit_margin": exit_margin, "exit_multiple": exit_mult,
        "interest_rate": rate, "exit_ebitda": ebitda, "exit_equity": exit_equity,
        "moic": moic, "irr": irr, "min_interest_cover": min_cover,
    })


def summarise(sim: pd.DataFrame, hurdle: float) -> dict:
    irr = sim["irr"]
    return {
        "n": len(sim),
        "p10": float(irr.quantile(0.10)), "p50": float(irr.quantile(0.50)),
        "p90": float(irr.quantile(0.90)), "mean": float(irr.mean()),
        "prob_hurdle": float((irr >= hurdle).mean()),
        "prob_loss": float((sim["moic"] < 1.0).mean()),
        "prob_wipeout": float((sim["exit_equity"] <= 0).mean()),
        "moic_p50": float(sim["moic"].median()),
    }


# Tornado: one driver at a time, low / high, everything else at base.
TORNADO_DRIVERS = [
    ("revenue_growth", "Revenue growth", -0.03, 0.03, "pp"),
    ("exit_margin", "Exit EBITDA margin", -0.01, 0.01, "pp"),
    ("exit_multiple", "Exit multiple", -1.0, 1.0, "x"),
    ("entry_multiple", "Entry multiple", 1.0, -1.0, "x"),   # paying more is the downside
    ("debt_multiple", "Leverage (debt / EBITDA)", -1.0, 1.0, "x"),
    ("interest_rate", "Interest rate", 0.02, -0.02, "pp"),
]


def tornado(p: LBOInputs) -> pd.DataFrame:
    base = run_lbo(p).irr
    rows = []
    for field, label, d_low, d_high, unit in TORNADO_DRIVERS:
        out = {}
        for tag, d in (("low", d_low), ("high", d_high)):
            v = getattr(p, field) + d
            if field in ("entry_multiple", "exit_multiple"):
                v = max(v, 0.5)
            if field in ("debt_multiple", "interest_rate"):
                v = max(v, 0.0)
            try:
                out[tag] = run_lbo(replace(p, **{field: v})).irr
            except ValueError:
                out[tag] = np.nan
            out[f"{tag}_value"] = v
        rows.append({"driver": label, "field": field, "unit": unit, "base": base,
                     "downside_irr": min(out["low"], out["high"]),
                     "upside_irr": max(out["low"], out["high"]),
                     "low_value": out["low_value"], "high_value": out["high_value"]})
    df = pd.DataFrame(rows)
    df["range"] = df["upside_irr"] - df["downside_irr"]
    return df.sort_values("range", ascending=True).reset_index(drop=True)


def max_entry_multiple(p: LBOInputs, target_irr: float, lo: float = 1.0, hi: float = 30.0,
                       tol: float = 1e-4) -> float | None:
    """Highest entry EV/EBITDA that still meets target_irr (IRR falls as price rises).

    Returns None if even `lo` misses the target, and `hi` if `hi` still clears it.
    """
    def irr_at(m: float) -> float:
        try:
            return run_lbo(replace(p, entry_multiple=m)).irr
        except ValueError:
            return -1.0

    if irr_at(lo) < target_irr:
        return None
    if irr_at(hi) >= target_irr:
        return hi
    for _ in range(80):
        mid = (lo + hi) / 2
        if irr_at(mid) >= target_irr:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return lo


def scenarios(p: LBOInputs) -> pd.DataFrame:
    """Downside / base / upside cases used in the memo."""
    cases = {
        "Downside": replace(p, revenue_growth=p.revenue_growth - 0.03,
                            exit_margin=p.exit_margin - 0.01,
                            exit_multiple=max(p.exit_multiple - 1.0, 0.5)),
        "Base": p,
        "Upside": replace(p, revenue_growth=p.revenue_growth + 0.03,
                          exit_margin=p.exit_margin + 0.01, exit_multiple=p.exit_multiple + 1.0),
    }
    rows = []
    for name, c in cases.items():
        r = run_lbo(c)
        rows.append({"Case": name, "Revenue growth": c.revenue_growth, "Exit margin": c.exit_margin,
                     "Exit multiple": c.exit_multiple, "Exit equity": r.exit_equity,
                     "MOIC": r.moic, "IRR": r.irr})
    return pd.DataFrame(rows)
