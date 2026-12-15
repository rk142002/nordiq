"""Data-integrity checks run every time a dataset is loaded.

FAIL = the app's numbers would be wrong; WARN = read before trusting results.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import schema


@dataclass
class Check:
    name: str
    status: str  # PASS | WARN | FAIL
    detail: str


def validate(df: pd.DataFrame) -> list[Check]:
    out: list[Check] = []

    missing = [c for c in schema.REQUIRED if c not in df.columns or df[c].isna().all()]
    out.append(Check("Required columns", "FAIL" if missing else "PASS",
                     f"missing: {', '.join(missing)}" if missing else "all present"))
    if missing:
        return out

    dup = int(df["deal_id"].duplicated().sum())
    out.append(Check("Unique deal IDs", "FAIL" if dup else "PASS",
                     f"{dup} duplicated IDs" if dup else f"{len(df)} unique"))

    r = df["rpr"].dropna()
    bad = int(((r <= 0) | (r > 1 + 1e-9)).sum())
    out.append(Check("RPR within (0, 1]", "FAIL" if bad else "PASS",
                     f"{bad} values outside" if bad else f"min {r.min():.3f}, max {r.max():.3f}"))

    v = df["deal_value_eur_m"].dropna()
    bad = int((v <= 0).sum())
    out.append(Check("Deal value positive", "FAIL" if bad else "PASS",
                     f"{bad} non-positive values" if bad else f"median EUR {v.median():.1f}m"))

    y = df["year"].dropna()
    bad = int(((y < 1990) | (y > 2030)).sum())
    out.append(Check("Plausible years", "WARN" if bad else "PASS",
                     f"{bad} outside 1990-2030" if bad else f"{int(y.min())}-{int(y.max())}"))

    both = df[["announce_date", "completion_date"]].dropna()
    bad = int((both["completion_date"] < both["announce_date"]).sum())
    out.append(Check("Completion after announcement", "WARN" if bad else "PASS",
                     f"{bad} deals complete before announcement" if bad
                     else f"{len(both)} deals with both dates"))

    non_nordic = int((~df["acquirer_country"].isin(schema.NORDIC) & df["acquirer_country"].notna()).sum())
    out.append(Check("Nordic acquirers", "WARN" if non_nordic else "PASS",
                     f"{non_nordic} acquirer countries outside FI/SE/NO/DK" if non_nordic
                     else "all FI/SE/NO/DK"))

    for col in ("ia_oroa_post", "pm_abn_oroa_post", "car_m5_p1"):
        share = df[col].isna().mean()
        status = "WARN" if share > 0.5 else "PASS"
        out.append(Check(f"Coverage: {schema.LABELS[col]}", status,
                         f"{(1 - share):.0%} of deals have a value"))

    ext = int((df[["ia_oroa_pre", "ia_oroa_post"]].abs() > 1).sum().sum())
    out.append(Check("OROA magnitude", "WARN" if ext else "PASS",
                     f"{ext} values above 100 % in absolute terms (units?)" if ext
                     else "all within ±100 %"))
    return out


def summary(checks: list[Check]) -> str:
    if any(c.status == "FAIL" for c in checks):
        return "FAIL"
    if any(c.status == "WARN" for c in checks):
        return "WARN"
    return "PASS"
