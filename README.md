# NORDIQ — Nordic M&A Intelligence

An interactive research tool for Nordic M&A, built as an independent extension of my BSc thesis in
finance at Aalto University. The thesis asks whether a listed acquirer's share price relative to its
52-week high before announcement (RPR) is associated with its operating performance after the deal.
NORDIQ turns the thesis's data pipeline and definitions into a tool an investment team could use:
screen historical deals, find comparables, test hypotheses on post-deal performance and model an
LBO.

![Home](docs/screenshots/home.png)

> **Data notice.** The public demo runs on a **synthetic** dataset with invented company names. The
> thesis uses licensed LSEG Workspace data, which is never stored in this repository. Aggregate sample
> counts from the thesis (the screening funnel) are shown because they are my own derived statistics.
> The hosted demo is shared by private link: it opens only with the key in the URL. Only a SHA-256
> hash of that key is stored here (`config/access.json`); local runs are never gated, and
> `NORDIQ_FORCE_GATE=1` previews the gate locally.

## Modules

| Page | What it does |
|---|---|
| **Home** | The research story: the question, the screening funnel (19,430 LSEG records → 606 base deals → 438 regression deals), the thesis's headline results, and an interactive 3D map of Nordic deal flows by year. |
| **Overview** | Deal activity by year, country and sector; target × payment mix; the sample-construction funnel; automated data-integrity checks. |
| **Deal Screener** | Filter by year, country, sector, target status, payment, geography, deal value and RPR. Click a deal for a profile with percentile ranks. **Comparables** ranks historical deals by similarity to a hypothetical transaction. **SQL console** runs sandboxed DuckDB queries. |
| **Performance** | Outcome by RPR quintile with 95% confidence intervals, Q5−Q1 Welch test, deal-level scatter plots and a regression builder with acquirer-clustered standard errors and year fixed effects. |
| **Deal Lab** | Annual LBO model with sources & uses, debt schedule and value-creation bridge. **Return risk:** 10,000-path Monte Carlo (IRR distribution, probability of clearing the hurdle and of loss), tornado chart, downside/base/upside cases and the maximum entry multiple that still meets the hurdle. **IC memo:** a three-page investment committee memo as a PDF, generated in one click. |
| **Ask NORDIQ** | Plain-English questions answered by Claude through NORDIQ's own tools (SQL, quintiles, regression, comparables, LBO). The model never computes numbers itself; every tool call and its output are shown. |

| | |
|---|---|
| ![Screener](docs/screenshots/screener.png) | ![Performance](docs/screenshots/performance.png) |
| ![Deal Lab](docs/screenshots/deal_lab.png) | ![Return risk](docs/screenshots/deal_lab_risk.png) |
| ![IC memo, page 1](docs/screenshots/ic_memo-1.png) | ![Overview](docs/screenshots/overview.png) |

## Architecture

```
app.py                  Streamlit entry point and navigation
views/                  One file per page (UI only)
engine/
  schema.py             Canonical deal schema, labels, units
  data_loader.py        Demo / private loaders, thesis column mapping
  validation.py         Integrity checks (PASS / WARN / FAIL)
  analytics.py          Screening, comparables, quintiles, clustered OLS
  lbo.py                LBO model, IRR, sensitivity grids
  montecarlo.py         Vectorised LBO simulation, tornado, max-entry-price solver
  memo.py               Rule-based IC memo content and PDF rendering (reportlab)
  ai_agent.py           Tool-use loop for Ask NORDIQ (Anthropic API), sandboxed tools
  geo.py                Acquirer -> target corridors for the flow map
ui/                     Theme, Plotly template, components, cached state, link gate
config/                 Thesis column map, research funnel, headline findings, link-key hash
data/demo/              Synthetic dataset (safe to publish)
data/private/           Your licensed file, git-ignored, local only
scripts/make_demo_data.py
tests/                  58 tests: LBO and simulation maths, memo, AI tool loop, data mapping, every page renders
```

Design rules: all financial calculations live in `engine/` as pure functions with unit tests; the UI
only formats and plots. The Monte Carlo uses a fixed seed, so results are reproducible. With every
volatility at zero the simulation reproduces the deterministic LBO exactly (tested).

## How the AI is kept honest

* The model gets tools, not data dumps: read-only SQL (DuckDB with file and network access disabled),
  quintile analysis, clustered regression, comparables and the LBO engine.
* Rules in the system prompt: every number must come from a tool result; |t| < 2 is called not
  significant; associations are not causal; demo data is labelled synthetic.
* Every answer shows its working (the SQL or tool inputs and the returned table).
* Ask NORDIQ is disabled on the private dataset, so licensed LSEG data never reaches an external API.
* The IC memo uses no AI at all: its text is generated by fixed rules from the model outputs.

## Methodology (as in the thesis)

* **RPR** — acquirer closing price six trading days before announcement divided by its 52-week high
  (Ma, Whidbee & Zhang, 2019, *JFE*).
* **IA-OROA** — EBITDA / lagged total assets minus the TRBC industry median; pre (years −3…−1) and
  post (years +1…+3) completion.
* **PM abnormal OROA** — post-deal IA-OROA minus that of performance-matched peers (Barber & Lyon,
  1996).
* **CAR[−5,+1]** — cumulative abnormal return around the announcement.
* Regressions report OLS coefficients with standard errors clustered by ultimate parent.

These are associations, not causal effects.

## LBO model conventions

Annual periods; debt sized on entry EBITDA in one senior tranche; interest on opening balance; no
interest on cash; tax on positive EBT with no loss carry-forward; FCF = net income + D&A − capex −
ΔNWC; exit equity = exit EV − debt + cash, floored at zero; no dividends or recaps. Unit tests check
the model against closed-form cases (e.g. a zero-friction deal reproduces MOIC = exit equity / entry
equity and IRR = MOIC^(1/n) − 1) and that the value-creation bridge sums exactly to exit equity.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
streamlit run app.py
```

To enable Ask NORDIQ, add `ANTHROPIC_API_KEY = "..."` to `.streamlit/secrets.toml` locally or to the
app's Secrets on Streamlit Community Cloud (optional: `NORDIQ_MODEL`). Without a key the page shows
the deterministic half of the system running live.

To use your own data locally, place it at `data/private/final_sample.csv` and adjust
`config/column_map_thesis.json` if column names differ. A **Dataset** switch appears in the sidebar.

## Limitations

* The demo data are synthetic; demo charts show how the tool works, not findings.
* Comparables use acquirer-level operating outcomes, not transaction multiples (target financials
  for private Nordic targets are rarely disclosed).
* The LBO model is deliberately compact (single tranche, annual, no revolver or management equity).
* Monte Carlo shocks are independent across drivers except growth and exit multiple; volatilities are
  user inputs, not estimated from data.

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md).
