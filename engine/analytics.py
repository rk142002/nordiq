"""Deterministic analytics: screening, comparables and post-deal performance.

No AI and no randomness here. Every function takes a canonical DataFrame and
returns plain pandas objects, so results can be unit-tested and audited.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import schema


# --------------------------------------------------------------------- screening
@dataclass
class ScreenFilters:
    years: tuple[int, int] | None = None
    countries: list[str] | None = None
    sectors: list[str] | None = None
    statuses: list[str] | None = None
    payments: list[str] | None = None
    cross_border: str = "All"                    # All | Domestic | Cross-border
    value_range: tuple[float, float] | None = None
    rpr_range: tuple[float, float] | None = None
    text: str = ""


def screen(df: pd.DataFrame, f: ScreenFilters) -> pd.DataFrame:
    m = pd.Series(True, index=df.index)
    if f.years:
        m &= df["year"].between(*f.years)
    if f.countries:
        m &= df["acquirer_country"].isin(f.countries)
    if f.sectors:
        m &= df["sector"].isin(f.sectors)
    if f.statuses:
        m &= df["target_status"].isin(f.statuses)
    if f.payments:
        m &= df["payment"].isin(f.payments)
    if f.cross_border == "Domestic":
        m &= df["cross_border"] == False  # noqa: E712  (NaN must not pass)
    elif f.cross_border == "Cross-border":
        m &= df["cross_border"] == True  # noqa: E712
    if f.value_range:
        m &= df["deal_value_eur_m"].between(*f.value_range)
    if f.rpr_range:
        m &= df["rpr"].between(*f.rpr_range)
    if f.text:
        t = f.text.lower()
        m &= (df["acquirer"].str.lower().str.contains(t, regex=False)
              | df["target"].str.lower().str.contains(t, regex=False))
    return df[m.fillna(False)]


def headline(df: pd.DataFrame) -> dict:
    """KPI values for a (filtered) deal set."""
    n = len(df)
    return {
        "deals": n,
        "acquirers": int(df["cluster_id"].nunique()) if n else 0,
        "median_value": float(df["deal_value_eur_m"].median()) if n else np.nan,
        "total_value": float(df["deal_value_eur_m"].sum()) if n else 0.0,
        "median_rpr": float(df["rpr"].median()) if n else np.nan,
        "cross_border_share": float(df["cross_border"].astype(float).mean()) if n else np.nan,
        "median_post": float(df["ia_oroa_post"].median()) if n else np.nan,
        "years": (int(df["year"].min()), int(df["year"].max())) if n else None,
    }


# ------------------------------------------------------------------- comparables
def comparables(df: pd.DataFrame, sector: str, country: str | None, deal_value: float,
                rel_size: float | None = None, status: str | None = None,
                k: int = 15) -> pd.DataFrame:
    """Nearest historical deals to a hypothetical transaction.

    Distance = |ln(value) gap| + |ln(relative size) gap| (if given)
             + 1.0 if sector differs + 0.5 if acquirer country differs
             + 0.5 if target status differs.
    Sector mismatch is penalised hardest because operating outcomes are
    industry-adjusted within sector.
    """
    d = df.dropna(subset=["deal_value_eur_m"]).copy()
    dist = (np.log(d["deal_value_eur_m"]) - np.log(max(deal_value, 1e-6))).abs()
    if rel_size and d["rel_size"].notna().any():
        dist = dist + (np.log(d["rel_size"].clip(lower=1e-4)) - np.log(rel_size)).abs().fillna(2.0)
    dist = dist + (d["sector"] != sector) * 1.0
    if country:
        dist = dist + (d["acquirer_country"] != country) * 0.5
    if status:
        dist = dist + (d["target_status"] != status) * 0.5
    d["similarity_distance"] = dist
    return d.nsmallest(k, "similarity_distance")


def outcome_summary(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, label in schema.OUTCOMES.items():
        s = d[col].dropna()
        rows.append({
            "Metric": label, "N": len(s),
            "Median": s.median() if len(s) else np.nan,
            "Mean": s.mean() if len(s) else np.nan,
            "Share > 0": (s > 0).mean() if len(s) else np.nan,
            "P25": s.quantile(0.25) if len(s) else np.nan,
            "P75": s.quantile(0.75) if len(s) else np.nan,
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- performance
def quintile_profile(df: pd.DataFrame, outcome: str, by: str | None = None) -> pd.DataFrame:
    """Mean outcome by RPR quintile with 95 % confidence intervals."""
    keys = ["rpr_quintile"] + ([by] if by else [])
    d = df.dropna(subset=[outcome, "rpr_quintile"] + ([by] if by else []))
    out = (d.groupby(keys, observed=True)
             .agg(n=(outcome, "count"), mean=(outcome, "mean"), median=(outcome, "median"),
                  sd=(outcome, "std"), mean_rpr=("rpr", "mean"))
             .reset_index())
    out["se"] = out["sd"] / np.sqrt(out["n"])
    out["ci_low"] = out["mean"] - 1.96 * out["se"]
    out["ci_high"] = out["mean"] + 1.96 * out["se"]
    return out


def high_minus_low(df: pd.DataFrame, outcome: str) -> dict:
    """Q5 - Q1 difference in means with a Welch t-test."""
    from scipy import stats
    d = df.dropna(subset=[outcome, "rpr_quintile"])
    q5 = d.loc[d["rpr_quintile"] == 5, outcome]
    q1 = d.loc[d["rpr_quintile"] == 1, outcome]
    if len(q5) < 3 or len(q1) < 3:
        return {"diff": np.nan, "t": np.nan, "p": np.nan, "n5": len(q5), "n1": len(q1)}
    t, p = stats.ttest_ind(q5, q1, equal_var=False)
    return {"diff": q5.mean() - q1.mean(), "t": float(t), "p": float(p), "n5": len(q5), "n1": len(q1)}


@dataclass
class RegResult:
    table: pd.DataFrame
    n: int
    clusters: int
    r2: float
    adj_r2: float
    spec: str


def regress(df: pd.DataFrame, outcome: str, regressors: list[str],
            year_fe: bool = False, cluster: str = "cluster_id") -> RegResult:
    """OLS with standard errors clustered by acquirer (ultimate parent)."""
    cols = [outcome] + regressors + [cluster] + (["year"] if year_fe else [])
    d = df[cols].dropna().copy()
    for c in regressors:
        d[c] = d[c].astype(float)
    X = d[regressors]
    if year_fe:
        fe = pd.get_dummies(d["year"].astype(int), prefix="y", drop_first=True, dtype=float)
        X = pd.concat([X, fe], axis=1)
    X = sm.add_constant(X, has_constant="add")
    y = d[outcome].astype(float)
    groups = pd.factorize(d[cluster])[0]
    if len(d) <= X.shape[1] + 2:
        raise ValueError(f"Too few observations ({len(d)}) for {X.shape[1]} parameters")
    res = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    keep = ["const"] + regressors
    table = pd.DataFrame({
        "Variable": [("Intercept" if k == "const" else schema.LABELS.get(k, schema.CONTROLS.get(k, k)))
                     for k in keep],
        "Coef.": res.params[keep].values,
        "Std. err.": res.bse[keep].values,
        "t": res.tvalues[keep].values,
        "p": res.pvalues[keep].values,
    })
    spec = f"{outcome} ~ " + " + ".join(regressors) + (" + year FE" if year_fe else "")
    return RegResult(table, int(res.nobs), int(len(np.unique(groups))),
                     float(res.rsquared), float(res.rsquared_adj), spec)


def stars(p: float) -> str:
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""
