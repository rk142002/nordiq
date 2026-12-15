"""Generate the synthetic NORDIQ demo dataset.

The file is SYNTHETIC. Company names are invented, every number is drawn from
random distributions, and nothing in it is LSEG data or a research result.
Only the rough category mix (countries, sectors, target types, payment) is
set to resemble the published composition of the thesis base sample, so the
demo looks like a realistic Nordic deal universe.

Usage:
    python scripts/make_demo_data.py            # writes data/demo/nordiq_demo_deals.csv
    python scripts/make_demo_data.py --n 800 --seed 11
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "demo" / "nordiq_demo_deals.csv"

COUNTRY_W = {"SE": 326, "FI": 117, "NO": 116, "DK": 47}
SECTOR_W = {
    "Technology": 213, "Industrials": 145, "Consumer Cyclicals": 65,
    "Healthcare": 57, "Consumer Non-Cyclicals": 55, "Basic Materials": 36,
    "Energy": 33,
}
STATUS_W = {"Private": 0.53, "Subsidiary": 0.31, "Public": 0.16}
PAY_W = {"Cash": 0.41, "Mixed": 0.27, "Stock": 0.13, "Other/unknown": 0.19}
SUFFIX = {"FI": "Oyj", "SE": "AB", "NO": "ASA", "DK": "A/S"}
TARGET_SUFFIX = {
    "FI": "Oy", "SE": "AB", "NO": "AS", "DK": "ApS", "DE": "GmbH", "UK": "Ltd",
    "US": "Inc.", "NL": "B.V.", "PL": "Sp. z o.o.", "FR": "SAS", "EE": "OÜ",
}
NON_NORDIC = ["DE", "UK", "US", "NL", "PL", "FR", "EE"]
SECTOR_WORD = {
    "Technology": ["Systems", "Digital", "Software", "Data"],
    "Industrials": ["Industries", "Engineering", "Machinery", "Group"],
    "Consumer Cyclicals": ["Retail", "Brands", "Living", "Group"],
    "Healthcare": ["Medical", "Health", "Diagnostics", "Care"],
    "Consumer Non-Cyclicals": ["Foods", "Consumer", "Nutrition", "Group"],
    "Basic Materials": ["Materials", "Minerals", "Chemicals", "Metals"],
    "Energy": ["Energy", "Offshore", "Power", "Resources"],
}
SYL_A = ["Vel", "Kor", "Tal", "Nor", "Ost", "Ark", "Sel", "Hal", "Lum", "Var",
         "Bry", "Fen", "Kaj", "Mer", "Sol", "Tor", "Ulv", "Ves", "Ryd", "Ask"]
SYL_B = ["kari", "vik", "rum", "dal", "ena", "lind", "nova", "holm", "sten",
         "vio", "berg", "mark", "tia", "lund", "ra", "sund", "ia", "ven"]
SYL_C = ["", "a", "en", "o", "is", "ex"]


def _name(rng: np.random.Generator, used: set[str]) -> str:
    for _ in range(1000):
        n = rng.choice(SYL_A) + rng.choice(SYL_B) + rng.choice(SYL_C)
        if n not in used:
            used.add(n)
            return n
    raise RuntimeError("name pool exhausted")


def _probs(d: dict) -> tuple[list, np.ndarray]:
    keys = list(d)
    w = np.array([d[k] for k in keys], dtype=float)
    return keys, w / w.sum()


def make(n: int = 600, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    used: set[str] = set()

    # Acquirer pool: ~0.58 acquirers per deal, Zipf-like deal counts.
    n_acq = int(n * 0.58)
    c_keys, c_p = _probs(COUNTRY_W)
    s_keys, s_p = _probs(SECTOR_W)
    acq = pd.DataFrame({
        "cluster_id": [f"P{i:04d}" for i in range(n_acq)],
        "acquirer_country": rng.choice(c_keys, n_acq, p=c_p),
        "sector": rng.choice(s_keys, n_acq, p=s_p),
    })
    acq["acquirer"] = [
        f"{_name(rng, used)} {rng.choice(SECTOR_WORD[s])} {SUFFIX[c]}"
        for s, c in zip(acq.sector, acq.acquirer_country)
    ]
    weight = 1.0 / np.arange(1, n_acq + 1) ** 0.35
    pick = rng.choice(n_acq, n, p=weight / weight.sum())
    df = acq.iloc[pick].reset_index(drop=True)

    # Announcement dates: few deals in 2009, peak in 2021.
    years = np.arange(2005, 2023)
    yw = np.array([24, 30, 38, 28, 12, 22, 28, 26, 24, 30, 34, 36, 40, 42, 36, 32, 66, 48], float)
    df["year"] = rng.choice(years, n, p=yw / yw.sum())
    day = rng.integers(0, 365, n)
    df["announce_date"] = pd.to_datetime(df["year"].astype(str) + "-01-01") + pd.to_timedelta(day, "D")
    df["completion_date"] = df["announce_date"] + pd.to_timedelta(rng.integers(10, 200, n), "D")

    # Deal characteristics.
    k, p = _probs(STATUS_W)
    df["target_status"] = rng.choice(k, n, p=p)
    k, p = _probs(PAY_W)
    df["payment"] = rng.choice(k, n, p=p)
    cross = rng.random(n) < 0.58
    nordic_other = [rng.choice([c for c in COUNTRY_W if c != h]) for h in df.acquirer_country]
    far = rng.choice(NON_NORDIC, n)
    is_far = rng.random(n) < 0.66
    df["target_country"] = np.where(~cross, df.acquirer_country, np.where(is_far, far, nordic_other))
    df["cross_border"] = cross
    df["target"] = [f"{_name(rng, used)} {TARGET_SUFFIX[c]}" for c in df.target_country]

    # Acquirer market cap first (listed firms, median ~EUR 190m), then deal size.
    mcap = np.clip(np.exp(rng.normal(np.log(190), 1.5, n)), 15, 60000)
    rel = np.clip(np.exp(rng.normal(np.log(0.167), 1.0, n)), 0.05, 4.0)
    df["deal_value_eur_m"] = np.round(np.clip(rel * mcap, 1, None), 1)
    df["rel_size"] = df["deal_value_eur_m"] / mcap
    df["ln_mcap"] = np.log(mcap)

    # RPR = price six days before announcement / 52-week high, capped at 1.
    rpr = 1 - rng.gamma(1.3, 0.15, n)
    rpr[rng.random(n) < 0.035] = 1.0
    df["rpr"] = np.clip(rpr, 0.05, 1.0)
    df["runup"] = 0.9 * (df["rpr"] - 0.8) + rng.normal(0.10, 0.28, n)
    df["leverage"] = np.clip(rng.beta(6, 5.3, n), 0.05, 0.95)
    df["mtb"] = np.exp(rng.normal(np.log(2.3), 0.6, n))

    # Operating performance. The RPR slope (0.06) is ARBITRARY and is not the
    # thesis estimate; it exists so the demo charts have something to show.
    pre = 0.035 + 0.09 * rng.standard_t(4, n)
    post = 0.02 + 0.5 * pre + 0.06 * (df["rpr"] - 0.8) + 0.07 * rng.standard_t(4, n)
    bench = 0.02 + 0.5 * pre + 0.03 * rng.standard_t(4, n)
    df["ia_oroa_pre"] = np.clip(pre, -0.6, 0.6)
    df["ia_oroa_post"] = np.clip(post, -0.6, 0.6)
    df["pm_abn_oroa_post"] = np.clip(post - bench, -0.6, 0.6)
    df["car_m5_p1"] = np.clip(
        0.01 - 0.015 * (df["target_status"] == "Public") + 0.07 * rng.standard_t(5, n), -0.5, 0.5)

    # Attrition like a real operating sample: outcomes missing for some deals.
    miss_op = rng.random(n) < 0.16
    df.loc[miss_op, ["ia_oroa_post", "pm_abn_oroa_post"]] = np.nan
    df.loc[rng.random(n) < 0.09, "car_m5_p1"] = np.nan

    df = df.sort_values("announce_date").reset_index(drop=True)
    df.insert(0, "deal_id", [f"D{i:05d}" for i in range(1, n + 1)])
    df["is_synthetic"] = True
    num = ["rel_size", "rpr", "runup", "leverage", "mtb", "ln_mcap", "ia_oroa_pre",
           "ia_oroa_post", "pm_abn_oroa_post", "car_m5_p1"]
    df[num] = df[num].round(4)
    df["announce_date"] = df["announce_date"].dt.date
    df["completion_date"] = df["completion_date"].dt.date
    cols = ["deal_id", "announce_date", "completion_date", "year", "acquirer", "acquirer_country",
            "cluster_id", "target", "target_country", "sector", "target_status", "payment",
            "cross_border", "deal_value_eur_m", "rel_size", "rpr", "runup", "ln_mcap",
            "leverage", "mtb", "car_m5_p1", "ia_oroa_pre", "ia_oroa_post",
            "pm_abn_oroa_post", "is_synthetic"]
    return df[cols]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    df = make(a.n, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df)} synthetic deals -> {a.out}")


if __name__ == "__main__":
    main()
