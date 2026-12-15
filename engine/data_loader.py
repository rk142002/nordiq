"""Load deal data into the canonical NORDIQ schema.

Two sources:
  * demo    - data/demo/nordiq_demo_deals.csv (synthetic, safe to publish)
  * private - data/private/final_sample.csv (your licensed thesis data; git-ignored,
              never deployed). Columns are mapped with config/column_map_thesis.json.

The functions here are pure pandas so they can be unit-tested without Streamlit.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import schema

ROOT = Path(__file__).resolve().parents[1]
DEMO_PATH = ROOT / "data" / "demo" / "nordiq_demo_deals.csv"
PRIVATE_DIR = ROOT / "data" / "private"
PRIVATE_NAMES = ["final_sample.csv", "analysis_dataset.csv"]
MAP_PATH = ROOT / "config" / "column_map_thesis.json"
FUNNEL_PATH = ROOT / "config" / "research_funnel.json"

_COUNTRY_ALIASES = {
    "finland": "FI", "sweden": "SE", "norway": "NO", "denmark": "DK",
    "fin": "FI", "swe": "SE", "nor": "NO", "dnk": "DK", "den": "DK",
    "helsinki": "FI", "stockholm": "SE", "oslo": "NO", "copenhagen": "DK",
}


@dataclass
class DatasetMeta:
    source: str                     # "demo" | "private"
    path: str
    synthetic: bool
    n_rows: int
    mapped: dict = field(default_factory=dict)    # canonical -> source column
    missing: list = field(default_factory=list)   # canonical columns not found


def private_path() -> Path | None:
    for name in PRIVATE_NAMES:
        p = PRIVATE_DIR / name
        if p.exists():
            return p
    return None


def normalise_country(x) -> str | float:
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    if s.upper() in schema.NORDIC:
        return s.upper()
    return _COUNTRY_ALIASES.get(s.lower(), s)


def finalise(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce types, add optional columns and derived variables."""
    df = df.copy()
    for c in schema.OPTIONAL:
        if c not in df.columns:
            df[c] = np.nan
    for c in schema.NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("announce_date", "completion_date"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    if df["year"].isna().all() and df["announce_date"].notna().any():
        df["year"] = df["announce_date"].dt.year
    df["year"] = df["year"].astype("Int64")
    df["deal_id"] = df["deal_id"].astype(str)
    df["acquirer_country"] = df["acquirer_country"].map(normalise_country)
    df["target_country"] = df["target_country"].map(normalise_country)
    if df["cross_border"].isna().all() and df["target_country"].notna().any():
        df["cross_border"] = df["target_country"] != df["acquirer_country"]
    df["cross_border"] = df["cross_border"].map(
        lambda v: np.nan if pd.isna(v) else str(v).strip().lower() in {"1", "1.0", "true", "yes"})
    df["acquirer"] = df["acquirer"].fillna("Acquirer of " + df["deal_id"])
    df["target"] = df["target"].fillna("Target of " + df["deal_id"])
    df["cluster_id"] = df["cluster_id"].fillna(df["acquirer"]).astype(str)
    df["chg_ia_oroa"] = df["ia_oroa_post"] - df["ia_oroa_pre"]
    df["is_public"] = (df["target_status"] == "Public").astype(float)
    df["is_stock"] = (df["payment"] == "Stock").astype(float)
    df.loc[df["target_status"].isna(), "is_public"] = np.nan
    df.loc[df["payment"].isna(), "is_stock"] = np.nan
    if df["rpr_quintile"].isna().all() and df["rpr"].notna().sum() >= 5:
        df["rpr_quintile"] = pd.qcut(df["rpr"].rank(method="first"), 5, labels=False) + 1
    df["rpr_quintile"] = pd.to_numeric(df["rpr_quintile"], errors="coerce").astype("Int64")
    return df.sort_values(["announce_date", "deal_id"], na_position="last").reset_index(drop=True)


def load_demo(path: Path = DEMO_PATH) -> tuple[pd.DataFrame, DatasetMeta]:
    raw = pd.read_csv(path)
    df = finalise(raw)
    meta = DatasetMeta("demo", str(path), True, len(df),
                       mapped={c: c for c in raw.columns}, missing=[])
    return df, meta


def apply_column_map(raw: pd.DataFrame, cmap: dict) -> tuple[pd.DataFrame, dict, list]:
    out, mapped, missing = pd.DataFrame(index=raw.index), {}, []
    for canon, candidates in cmap.get("columns", {}).items():
        if isinstance(candidates, str):
            candidates = [candidates]
        hit = next((c for c in candidates if c in raw.columns), None)
        if hit is None:
            missing.append(canon)
        else:
            out[canon] = raw[hit]
            mapped[canon] = hit
    for canon, spec in cmap.get("dummies", {}).items():
        if canon in out.columns:
            continue
        default = spec.get("_else")
        cat = pd.Series(default, index=raw.index, dtype=object)
        used = False
        for label, col in spec.items():
            if label == "_else" or col not in raw.columns:
                continue
            flag = pd.to_numeric(raw[col], errors="coerce").fillna(0) > 0
            cat[flag & (cat == default)] = label
            used = True
        if used:
            out[canon] = cat
            mapped[canon] = "dummies: " + ", ".join(v for k, v in spec.items() if k != "_else")
        else:
            missing.append(canon)
    return out, mapped, missing


def load_private(path: Path | None = None, map_path: Path = MAP_PATH) -> tuple[pd.DataFrame, DatasetMeta]:
    path = path or private_path()
    if path is None:
        raise FileNotFoundError("No private dataset in data/private/")
    raw = pd.read_csv(path)
    cmap = json.loads(Path(map_path).read_text(encoding="utf-8"))
    mapped_df, mapped, missing = apply_column_map(raw, cmap)
    df = finalise(mapped_df)
    return df, DatasetMeta("private", str(path), False, len(df), mapped, missing)


def load(source: str = "demo") -> tuple[pd.DataFrame, DatasetMeta]:
    return load_private() if source == "private" else load_demo()


def load_funnel(path: Path = FUNNEL_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
