"""Canonical NORDIQ deal schema.

Every data source (synthetic demo file or the private thesis dataset) is mapped
onto these column names before anything else in the app touches it.
Ratios are stored as fractions (0.034 = 3.4 %).
"""

COUNTRIES = {"FI": "Finland", "SE": "Sweden", "NO": "Norway", "DK": "Denmark"}
NORDIC = set(COUNTRIES)

TARGET_STATUSES = ["Private", "Subsidiary", "Public"]
PAYMENTS = ["Cash", "Mixed", "Stock", "Other/unknown"]

# Columns every dataset must provide (after mapping).
REQUIRED = ["deal_id", "year", "acquirer_country", "sector", "deal_value_eur_m", "rpr"]

# Optional columns. Missing ones are created empty so the UI can rely on them.
OPTIONAL = [
    "acquirer", "target", "target_country", "announce_date", "completion_date",
    "target_status", "payment", "cross_border", "rel_size", "car_m5_p1",
    "ia_oroa_pre", "ia_oroa_post", "pm_abn_oroa_post", "ln_mcap", "leverage",
    "mtb", "runup", "cluster_id", "rpr_quintile",
]

NUMERIC = [
    "year", "deal_value_eur_m", "rel_size", "rpr", "car_m5_p1", "ia_oroa_pre",
    "ia_oroa_post", "pm_abn_oroa_post", "ln_mcap", "leverage", "mtb", "runup",
]

LABELS = {
    "deal_id": "Deal ID",
    "acquirer": "Acquirer",
    "target": "Target",
    "announce_date": "Announced",
    "completion_date": "Completed",
    "year": "Year",
    "acquirer_country": "Acquirer country",
    "target_country": "Target country",
    "sector": "Sector (TRBC)",
    "target_status": "Target status",
    "payment": "Payment",
    "cross_border": "Cross-border",
    "deal_value_eur_m": "Deal value (EUR m)",
    "rel_size": "Relative size",
    "rpr": "RPR (52-week-high ratio)",
    "rpr_quintile": "RPR quintile",
    "car_m5_p1": "CAR[−5,+1]",
    "ia_oroa_pre": "IA-OROA pre (yrs −3…−1)",
    "ia_oroa_post": "IA-OROA post (yrs +1…+3)",
    "chg_ia_oroa": "Change in IA-OROA",
    "pm_abn_oroa_post": "PM abnormal OROA",
    "ln_mcap": "ln(Market cap)",
    "leverage": "Leverage",
    "mtb": "Market-to-book",
    "runup": "12-month run-up",
}

# Outcomes the Performance page can analyse.
OUTCOMES = {
    "ia_oroa_post": "Post-deal industry-adjusted OROA",
    "pm_abn_oroa_post": "Performance-matched abnormal OROA",
    "chg_ia_oroa": "Change in IA-OROA (post − pre)",
    "car_m5_p1": "Announcement CAR[−5,+1]",
}

# Candidate controls for the regression builder.
CONTROLS = {
    "ia_oroa_pre": "Pre-deal IA-OROA",
    "ln_mcap": "ln(Market cap)",
    "leverage": "Leverage",
    "mtb": "Market-to-book",
    "rel_size": "Relative size",
    "runup": "12-month run-up",
    "is_public": "Public target (dummy)",
    "is_stock": "Stock payment (dummy)",
    "cross_border": "Cross-border (dummy)",
}

# Columns shown as percentages in tables.
PERCENT_COLS = {
    "rel_size", "car_m5_p1", "ia_oroa_pre", "ia_oroa_post", "pm_abn_oroa_post",
    "chg_ia_oroa", "leverage", "runup",
}
