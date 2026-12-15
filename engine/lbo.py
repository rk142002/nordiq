"""Leveraged buyout model for the Deal Lab.

Deterministic and annual. Conventions (stated in the UI as well):
  * Entry EV = entry EBITDA x entry multiple; fees are funded with equity.
  * Debt is sized as a multiple of entry EBITDA, one senior tranche.
  * Interest is charged on opening debt (no circularity); no interest on cash.
  * Tax = tax rate x max(EBT, 0); losses are not carried forward.
  * Free cash flow = net income + D&A - capex - change in NWC.
  * Mandatory amortisation = % of initial debt per year; a share of the
    remaining FCF sweeps debt; the rest accumulates as cash.
  * Exit equity = exit EV - debt + cash, floored at zero (limited liability).
  * No dividends or recaps, so equity cash flows are entry and exit only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LBOInputs:
    revenue: float = 20.0            # EUR m, last twelve months at entry
    ebitda_margin: float = 0.12      # entry margin
    exit_margin: float = 0.13        # margin in the exit year (linear path)
    revenue_growth: float = 0.06     # annual
    entry_multiple: float = 7.0      # EV / EBITDA
    exit_multiple: float = 7.0
    debt_multiple: float = 3.0       # debt / entry EBITDA
    interest_rate: float = 0.07
    amortisation: float = 0.05       # % of initial debt per year
    cash_sweep: float = 0.50         # % of FCF after amortisation
    tax_rate: float = 0.20
    da_pct: float = 0.025            # D&A, % of revenue
    capex_pct: float = 0.03          # capex, % of revenue
    nwc_pct: float = 0.10            # NWC, % of incremental revenue
    fees_pct: float = 0.02           # transaction fees, % of entry EV
    years: int = 5


@dataclass
class LBOResult:
    inputs: LBOInputs
    sources_uses: pd.DataFrame
    projection: pd.DataFrame
    entry_ev: float
    entry_equity: float
    entry_debt: float
    exit_ev: float
    exit_net_debt: float
    exit_equity: float
    moic: float
    irr: float
    bridge: pd.DataFrame
    warnings: list[str]


def irr(cashflows: list[float], lo: float = -0.9999, hi: float = 10.0, tol: float = 1e-10) -> float:
    """IRR by bisection. Returns NaN if no sign change exists."""
    cf = np.asarray(cashflows, dtype=float)
    t = np.arange(len(cf))

    def npv(r: float) -> float:
        return float(np.sum(cf / (1 + r) ** t))

    f_lo, f_hi = npv(lo), npv(hi)
    if np.sign(f_lo) == np.sign(f_hi):
        return float("nan")
    for _ in range(300):
        mid = (lo + hi) / 2
        f_mid = npv(mid)
        if abs(f_mid) < tol or (hi - lo) < tol:
            return mid
        if np.sign(f_mid) == np.sign(f_lo):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return (lo + hi) / 2


def run_lbo(p: LBOInputs) -> LBOResult:
    if p.years < 1:
        raise ValueError("Holding period must be at least one year")
    if p.revenue <= 0 or p.entry_multiple <= 0:
        raise ValueError("Revenue and entry multiple must be positive")

    warnings: list[str] = []
    ebitda0 = p.revenue * p.ebitda_margin
    entry_ev = ebitda0 * p.entry_multiple
    fees = entry_ev * p.fees_pct
    debt0 = ebitda0 * p.debt_multiple
    if debt0 > entry_ev:
        warnings.append("Debt exceeds entry enterprise value; capped at 100 % of EV.")
        debt0 = entry_ev
    equity0 = entry_ev + fees - debt0
    if equity0 <= 0:
        raise ValueError("Sponsor equity is zero or negative; reduce leverage")

    rows = []
    rev_prev, debt, cash = p.revenue, debt0, 0.0
    for t in range(1, p.years + 1):
        rev = rev_prev * (1 + p.revenue_growth)
        margin = p.ebitda_margin + (p.exit_margin - p.ebitda_margin) * t / p.years
        ebitda = rev * margin
        da = rev * p.da_pct
        ebit = ebitda - da
        interest = debt * p.interest_rate
        ebt = ebit - interest
        tax = max(ebt, 0.0) * p.tax_rate
        ni = ebt - tax
        capex = rev * p.capex_pct
        d_nwc = (rev - rev_prev) * p.nwc_pct
        fcf = ni + da - capex - d_nwc
        mandatory = min(debt0 * p.amortisation, debt)
        after_mand = fcf - mandatory
        sweep = min(max(after_mand, 0.0) * p.cash_sweep, debt - mandatory)
        cash += after_mand - sweep
        opening = debt
        debt = debt - mandatory - sweep
        if cash < -1e-9:
            warnings.append(f"Year {t}: cash turns negative ({cash:.2f}m); "
                            "a revolver draw would be needed.")
        rows.append({
            "Year": t, "Revenue": rev, "EBITDA": ebitda, "EBITDA margin": margin,
            "D&A": da, "EBIT": ebit, "Interest": interest, "Tax": tax,
            "Net income": ni, "Capex": capex, "Change in NWC": d_nwc,
            "Free cash flow": fcf, "Opening debt": opening,
            "Mandatory repayment": mandatory, "Cash sweep": sweep,
            "Closing debt": debt, "Cash": cash, "Net debt": debt - cash,
            "Net debt / EBITDA": (debt - cash) / ebitda if ebitda > 0 else np.nan,
            "Interest cover (EBITDA / interest)": ebitda / interest if interest > 0 else np.nan,
        })
        rev_prev = rev

    proj = pd.DataFrame(rows)
    ebitda_n = float(proj["EBITDA"].iloc[-1])
    exit_ev = ebitda_n * p.exit_multiple
    net_debt_n = float(proj["Net debt"].iloc[-1])
    exit_equity_raw = exit_ev - net_debt_n
    if exit_equity_raw < 0:
        warnings.append("Exit equity is negative; equity is wiped out (floored at zero).")
    exit_equity = max(exit_equity_raw, 0.0)
    moic = exit_equity / equity0
    cfs = [-equity0] + [0.0] * (p.years - 1) + [exit_equity]
    r = irr(cfs) if exit_equity > 0 else -1.0

    if (proj["Interest cover (EBITDA / interest)"].dropna() < 2.0).any():
        warnings.append("Interest cover falls below 2.0x in at least one year.")

    su = pd.DataFrame({
        "Sources": ["Senior debt", "Sponsor equity", "Total"],
        "Sources (EUR m)": [debt0, equity0, debt0 + equity0],
        "Uses": ["Enterprise value", "Transaction fees", "Total"],
        "Uses (EUR m)": [entry_ev, fees, entry_ev + fees],
    })
    bridge = pd.DataFrame({
        "Driver": ["Entry equity", "EBITDA growth", "Multiple change",
                   "Debt paydown & cash", "Fees", "Exit equity"],
        "EUR m": [equity0,
                  (ebitda_n - ebitda0) * p.entry_multiple,
                  (p.exit_multiple - p.entry_multiple) * ebitda_n,
                  debt0 - net_debt_n,
                  -fees,
                  exit_equity_raw],
    })
    return LBOResult(p, su, proj, entry_ev, equity0, debt0, exit_ev, net_debt_n,
                     exit_equity, moic, r, bridge, list(dict.fromkeys(warnings)))


def sensitivity(base: LBOInputs, x_param: str, x_values, y_param: str, y_values,
                metric: str = "irr") -> pd.DataFrame:
    """Grid of IRR (or MOIC) for two input parameters. Invalid cells are NaN."""
    grid = pd.DataFrame(index=list(y_values), columns=list(x_values), dtype=float)
    for yv in y_values:
        for xv in x_values:
            try:
                res = run_lbo(replace(base, **{x_param: xv, y_param: yv}))
                grid.loc[yv, xv] = getattr(res, metric)
            except ValueError:
                grid.loc[yv, xv] = np.nan
    grid.index.name, grid.columns.name = y_param, x_param
    return grid


def inputs_dict(p: LBOInputs) -> dict:
    return asdict(p)
