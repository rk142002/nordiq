"""Deal-flow geography: country anchors and acquirer -> target corridors."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Anchor each country at its capital or main financial centre (lat, lon, label).
ANCHORS = {
    "FI": (60.17, 24.94, "Finland"), "SE": (59.33, 18.07, "Sweden"), "NO": (59.91, 10.75, "Norway"),
    "DK": (55.68, 12.57, "Denmark"), "DE": (52.52, 13.40, "Germany"), "UK": (51.51, -0.13, "United Kingdom"),
    "US": (40.71, -74.01, "United States"), "NL": (52.37, 4.90, "Netherlands"), "PL": (52.23, 21.01, "Poland"),
    "FR": (48.86, 2.35, "France"), "EE": (59.44, 24.75, "Estonia"), "ES": (40.42, -3.70, "Spain"),
    "IT": (45.46, 9.19, "Italy"), "CH": (47.37, 8.54, "Switzerland"), "BE": (50.85, 4.35, "Belgium"),
    "AT": (48.21, 16.37, "Austria"), "IE": (53.35, -6.26, "Ireland"), "LT": (54.69, 25.28, "Lithuania"),
    "LV": (56.95, 24.11, "Latvia"), "CZ": (50.08, 14.44, "Czech Republic"), "CA": (43.65, -79.38, "Canada"),
    "AU": (-33.87, 151.21, "Australia"), "CN": (31.23, 121.47, "China"), "IN": (19.08, 72.88, "India"),
    "JP": (35.68, 139.69, "Japan"), "SG": (1.35, 103.82, "Singapore"), "BR": (-23.55, -46.63, "Brazil"),
    "IS": (64.15, -21.94, "Iceland"), "PT": (38.72, -9.14, "Portugal"), "HU": (47.50, 19.04, "Hungary"),
}
_ALIASES = {v[2].lower(): k for k, v in ANCHORS.items()}
_ALIASES.update({"gb": "UK", "great britain": "UK", "england": "UK", "usa": "US", "united states of america": "US",
                 "czechia": "CZ", "the netherlands": "NL", "holland": "NL"})


def to_code(x) -> str | None:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    s = str(x).strip()
    if s.upper() in ANCHORS:
        return s.upper()
    return _ALIASES.get(s.lower())


def corridors(df: pd.DataFrame, year_to: int | None = None, year_from: int | None = None) -> pd.DataFrame:
    """Deal counts and value by acquirer country -> target country."""
    d = df.copy()
    if year_from is not None:
        d = d[d["year"] >= year_from]
    if year_to is not None:
        d = d[d["year"] <= year_to]
    d["src"] = d["acquirer_country"].map(to_code)
    d["dst"] = d["target_country"].map(to_code)
    d.loc[d["dst"].isna() & (d["cross_border"] == False), "dst"] = d["src"]  # noqa: E712
    d = d.dropna(subset=["src", "dst"])
    g = (d.groupby(["src", "dst"]).agg(deals=("deal_id", "count"), value=("deal_value_eur_m", "sum"))
           .reset_index())
    for side in ("src", "dst"):
        g[f"{side}_lat"] = g[side].map(lambda c: ANCHORS[c][0])
        g[f"{side}_lon"] = g[side].map(lambda c: ANCHORS[c][1])
        g[f"{side}_name"] = g[side].map(lambda c: ANCHORS[c][2])
    g["domestic"] = g["src"] == g["dst"]
    return g.sort_values("deals", ascending=False).reset_index(drop=True)


def mapped_share(df: pd.DataFrame) -> float:
    """Share of deals whose corridor can be drawn."""
    src = df["acquirer_country"].map(to_code).notna()
    dst = df["target_country"].map(to_code).notna() | (df["cross_border"] == False)  # noqa: E712
    return float((src & dst).mean()) if len(df) else 0.0
