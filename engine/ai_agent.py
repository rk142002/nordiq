"""Ask NORDIQ: a language model that answers only through the app's own tools.

The model never computes or recalls numbers itself. It chooses a tool (SQL over the deal
table, quintile analysis, clustered regression, comparables, LBO and return risk), the
deterministic engine runs it, and the model writes up the result. Every tool call and its
output are returned so the UI can show the working.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field, replace

import duckdb
import pandas as pd

from . import analytics, schema
from .lbo import LBOInputs, run_lbo
from .montecarlo import MCSettings, max_entry_multiple, simulate, summarise

MAX_ROWS = 50
MAX_CHARS = 6000
DEFAULT_MODEL = "claude-sonnet-5-5"

COLUMNS = {
    "deal_id": "deal identifier", "announce_date": "announcement date", "completion_date": "completion date",
    "year": "announcement year (int)", "acquirer": "acquirer name", "acquirer_country": "FI, SE, NO or DK",
    "target": "target name", "target_country": "target country code (e.g. SE, DE, UK, US)",
    "sector": "acquirer TRBC economic sector", "target_status": "Private, Subsidiary or Public",
    "payment": "Cash, Mixed, Stock or Other/unknown", "cross_border": "boolean",
    "deal_value_eur_m": "deal value, EUR million", "rel_size": "deal value / acquirer market cap (fraction)",
    "rpr": "acquirer price 6 trading days before announcement / 52-week high, 0..1",
    "rpr_quintile": "1 (furthest below high) .. 5 (nearest high)",
    "car_m5_p1": "announcement cumulative abnormal return, days -5..+1 (fraction)",
    "ia_oroa_pre": "industry-adjusted EBITDA/lagged assets, years -3..-1 (fraction)",
    "ia_oroa_post": "industry-adjusted EBITDA/lagged assets, years +1..+3 (fraction)",
    "chg_ia_oroa": "ia_oroa_post - ia_oroa_pre (fraction)",
    "pm_abn_oroa_post": "post-deal OROA minus performance-matched peers (fraction)",
    "ln_mcap": "log acquirer market cap", "leverage": "liabilities / assets", "mtb": "market-to-book",
    "runup": "12-month stock run-up (fraction)", "cluster_id": "ultimate parent id",
}

TOOLS = [
    {"name": "query_deals",
     "description": "Run ONE read-only DuckDB SQL SELECT (or WITH) over the table `deals`, one row per "
                    "acquisition. Use for counts, sums, medians, rankings and filters. Ratios are fractions "
                    "(0.05 = 5%). Returns at most 50 rows.",
     "input_schema": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}},
    {"name": "rpr_quintiles",
     "description": "Mean, median and 95% CI of an outcome by RPR quintile, plus a Q5-Q1 Welch test.",
     "input_schema": {"type": "object", "properties": {
         "outcome": {"type": "string", "enum": list(schema.OUTCOMES)},
         "sector": {"type": "string", "description": "optional sector filter"}}, "required": ["outcome"]}},
    {"name": "regression",
     "description": "OLS of an outcome on RPR plus controls, standard errors clustered by ultimate parent.",
     "input_schema": {"type": "object", "properties": {
         "outcome": {"type": "string", "enum": list(schema.OUTCOMES)},
         "controls": {"type": "array", "items": {"type": "string", "enum": list(schema.CONTROLS)}},
         "year_fe": {"type": "boolean"}}, "required": ["outcome"]}},
    {"name": "find_comparables",
     "description": "Most similar historical deals to a hypothetical transaction and how acquirers performed after.",
     "input_schema": {"type": "object", "properties": {
         "sector": {"type": "string"}, "acquirer_country": {"type": "string", "enum": list(schema.COUNTRIES)},
         "deal_value_eur_m": {"type": "number"},
         "target_status": {"type": "string", "enum": schema.TARGET_STATUSES},
         "k": {"type": "integer", "minimum": 3, "maximum": 30}}, "required": ["sector", "deal_value_eur_m"]}},
    {"name": "lbo_returns",
     "description": "LBO returns for a case. Unspecified inputs use the defaults (revenue 20, margin 0.12, exit "
                    "margin 0.13, growth 0.06, entry and exit 7.0x, debt 3.0x EBITDA, rate 0.07, 5 years). "
                    "Rates and margins are fractions. Returns IRR, MOIC, simulated risk and max entry multiple.",
     "input_schema": {"type": "object", "properties": {
         k: {"type": "number"} for k in ("revenue", "ebitda_margin", "exit_margin", "revenue_growth",
                                         "entry_multiple", "exit_multiple", "debt_multiple", "interest_rate",
                                         "years", "hurdle")}}},
]


@dataclass
class Step:
    tool: str
    input: dict
    output: str
    table: pd.DataFrame | None = None


@dataclass
class Answer:
    text: str
    steps: list[Step] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


def system_prompt(df: pd.DataFrame, synthetic: bool) -> str:
    cols = "\n".join(f"- {k}: {v}" for k, v in COLUMNS.items())
    data = ("SYNTHETIC demo data with invented company names. Whenever you report numbers, say they come "
            "from the synthetic demo dataset." if synthetic else "the private research dataset.")
    return f"""You are the research analyst inside NORDIQ, a Nordic M&A intelligence tool built on a BSc thesis.
The table `deals` holds {len(df)} completed control acquisitions by listed Nordic acquirers, {int(df['year'].min())}-{int(df['year'].max())}: {data}

Columns:
{cols}

Rules:
1. Every number in your answer must come from a tool result in this conversation. Never estimate, recall or invent numbers, names or citations.
2. Use the fewest tool calls that answer the question (usually one or two), then answer.
3. Lead with the answer in at most 120 words. Give N. Show percentages with one decimal (convert fractions).
4. Statistics: if |t| < 2 say the result is not statistically significant. These are associations, not causal effects.
5. If a question cannot be answered with these data or tools, say so briefly and suggest what can be answered.
6. Reply in the language the user writes in.
Context: RPR is the thesis's key variable (Ma, Whidbee and Zhang, 2019). IA-OROA and PM abnormal OROA measure post-deal operating performance (Barber and Lyon, 1996)."""


# ------------------------------------------------------------------ tools
def _fmt_table(t: pd.DataFrame, pct_cols=()) -> str:
    t = t.copy()
    for c in pct_cols:
        if c in t.columns:
            t[c] = (t[c] * 100).round(2).astype(str) + "%"
    return t.to_csv(index=False)


def _sql(df: pd.DataFrame, sql: str) -> pd.DataFrame:
    q = sql.strip().rstrip(";")
    if not re.match(r"^\s*(select|with)\b", q, flags=re.I) or ";" in q:
        raise ValueError("Only a single SELECT or WITH statement is allowed.")
    con = duckdb.connect(config={"enable_external_access": False})
    try:
        con.register("deals", df.drop(columns=["is_public", "is_stock"], errors="ignore"))
        con.execute("SET lock_configuration = true")
        return con.execute(q).df()
    finally:
        con.close()


def dispatch(name: str, args: dict, df: pd.DataFrame) -> tuple[str, pd.DataFrame | None]:
    try:
        if name == "query_deals":
            res = _sql(df, str(args.get("sql", "")))
            shown = res.head(MAX_ROWS)
            return f"{shown.to_csv(index=False)}\n(rows: {len(res)}, shown: {len(shown)})", shown
        if name == "rpr_quintiles":
            d = df if not args.get("sector") else df[df["sector"] == args["sector"]]
            prof = analytics.quintile_profile(d, args["outcome"])
            hml = analytics.high_minus_low(d, args["outcome"])
            out = _fmt_table(prof[["rpr_quintile", "n", "mean_rpr", "mean", "median", "ci_low", "ci_high"]],
                             ("mean", "median", "ci_low", "ci_high"))
            return out + f"\nQ5-Q1 difference {hml['diff'] * 100:.2f} pp, Welch t {hml['t']:.2f}, p {hml['p']:.3f}", prof
        if name == "regression":
            res = analytics.regress(df, args["outcome"], ["rpr"] + list(args.get("controls") or []),
                                    year_fe=bool(args.get("year_fe", False)))
            out = res.table.to_csv(index=False)
            return out + f"\nN {res.n}, clusters {res.clusters}, R2 {res.r2:.3f}, spec: {res.spec}", res.table
        if name == "find_comparables":
            comps = analytics.comparables(df, args["sector"], args.get("acquirer_country"),
                                          float(args["deal_value_eur_m"]), None, args.get("target_status"),
                                          k=int(args.get("k", 12)))
            cols = ["year", "acquirer", "target", "sector", "acquirer_country", "target_status",
                    "deal_value_eur_m", "ia_oroa_post", "pm_abn_oroa_post"]
            summ = analytics.outcome_summary(comps)
            out = (_fmt_table(comps[cols], ("ia_oroa_post", "pm_abn_oroa_post"))
                   + "\nSummary:\n" + _fmt_table(summ, ("Median", "Mean", "Share > 0", "P25", "P75")))
            return out, comps[cols]
        if name == "lbo_returns":
            allowed = {k: v for k, v in args.items() if k in LBOInputs.__dataclass_fields__ and v is not None}
            if "years" in allowed:
                allowed["years"] = int(allowed["years"])
            p = replace(LBOInputs(), **allowed)
            hurdle = float(args.get("hurdle", 0.20))
            r = run_lbo(p)
            mc = summarise(simulate(p, MCSettings(n=5000)), hurdle)
            m = max_entry_multiple(p, hurdle)
            out = {"inputs": asdict(p), "entry_ev": r.entry_ev, "equity": r.entry_equity, "exit_equity": r.exit_equity,
                   "moic": r.moic, "irr": r.irr, "hurdle": hurdle, "simulated": mc,
                   "max_entry_multiple_for_hurdle": m, "warnings": r.warnings}
            return json.dumps(out, default=float, indent=0), None
        return f"ERROR: unknown tool {name}", None
    except Exception as exc:  # returned to the model so it can correct itself
        return f"ERROR: {exc}", None


# ------------------------------------------------------------------ loop
def _block_dict(b) -> dict:
    if b.type == "text":
        return {"type": "text", "text": b.text}
    if b.type == "tool_use":
        return {"type": "tool_use", "id": b.id, "name": b.name, "input": b.input}
    return {"type": b.type}


def ask(question: str, df: pd.DataFrame, synthetic: bool, client, model: str = DEFAULT_MODEL,
        history: list[dict] | None = None, max_turns: int = 6) -> Answer:
    messages = list(history or []) + [{"role": "user", "content": question}]
    steps: list[Step] = []
    tin = tout = 0
    system = system_prompt(df, synthetic)
    for _ in range(max_turns):
        resp = client.messages.create(model=model, max_tokens=1000, system=system, tools=TOOLS, messages=list(messages))
        usage = getattr(resp, "usage", None)
        if usage is not None:
            tin += getattr(usage, "input_tokens", 0) or 0
            tout += getattr(usage, "output_tokens", 0) or 0
        messages.append({"role": "assistant", "content": [_block_dict(b) for b in resp.content]})
        if resp.stop_reason != "tool_use":
            text = "".join(b.text for b in resp.content if b.type == "text").strip()
            return Answer(text or "(no answer)", steps, tin, tout)
        results = []
        for b in resp.content:
            if b.type != "tool_use":
                continue
            out, table = dispatch(b.name, dict(b.input or {}), df)
            steps.append(Step(b.name, dict(b.input or {}), out, table))
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": out[:MAX_CHARS]})
        messages.append({"role": "user", "content": results})
    return Answer("I could not finish the analysis within the step limit. Try a narrower question.", steps, tin, tout)
