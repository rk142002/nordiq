# NORDIQ — Nordic M&A Intelligence

An interactive research tool for Nordic M&A, built as an independent extension of my BSc thesis in
finance at Aalto University. The thesis asks whether a listed acquirer's share price relative to its
52-week high before announcement (RPR) is associated with its operating performance after the deal.
NORDIQ turns the thesis's data pipeline and definitions into a tool an investment team could use:
screen historical deals, find comparables, test hypotheses on post-deal performance and model an
LBO.

![Overview](docs/screenshots/overview.png)

> **Data notice.** The public demo runs on a **synthetic** dataset with invented company names. The
> thesis uses licensed LSEG Workspace data, which is never stored in this repository. Aggregate sample
> counts from the thesis (the screening funnel) are shown because they are my own derived statistics.
> The hosted demo is shared by private link: it opens only with the key in the URL. Only a SHA-256
> hash of that key is stored here (`config/access.json`); local runs are never gated, and
> `NORDIQ_FORCE_GATE=1` previews the gate locally.

## Modules

| Page | What it does |
|---|---|
| **Overview** | Deal activity by year, country and sector; target × payment mix; the thesis sample-construction funnel (19,430 LSEG records → 606 base deals → 438 regression deals); automated data-integrity checks. |
| **Deal Screener** | Filter by year, country, sector, target status, payment, geography, deal value and RPR. Click a deal for a profile with percentile ranks. **Comparables** ranks historical deals by similarity to a hypothetical transaction and summarises acquirer outcomes. **SQL console** runs sandboxed DuckDB queries. |
| **Performance** | Outcome by RPR quintile with 95% confidence intervals (optionally split by geography or target type), Q5−Q1 Welch test, deal-level scatter plots and a regression builder with acquirer-clustered standard errors and year fixed effects. |
| **Deal Lab** | Annual LBO model: sources & uses, operating case, debt schedule with mandatory amortisation and cash sweep, MOIC/IRR, an equity value-creation bridge, and IRR sensitivity heatmaps around a hurdle rate. |

| | |
|---|---|
| ![Screener](docs/screenshots/screener.png) | ![Performance](docs/screenshots/performance.png) |
| ![Deal Lab](docs/screenshots/deal_lab.png) | |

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
ui/                     Theme, Plotly template, components, cached state
config/                 Thesis column map, research funnel (aggregate counts)
data/demo/              Synthetic dataset (safe to publish)
data/private/           Your licensed file, git-ignored, local only
scripts/make_demo_data.py
tests/                  29 tests: LBO maths, data mapping, validation, every page renders
```

Design rules: all financial calculations live in `engine/` as pure functions with unit tests; the UI
only formats and plots. Nothing is random at run time.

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

To use your own data locally, place it at `data/private/final_sample.csv` and adjust
`config/column_map_thesis.json` if column names differ. A **Dataset** switch appears in the sidebar.

## Limitations

* The demo data are synthetic; demo charts show how the tool works, not findings.
* Comparables use acquirer-level operating outcomes, not transaction multiples (target financials
  for private Nordic targets are rarely disclosed).
* The LBO model is deliberately compact (single tranche, annual, no revolver or management equity).

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md): an AI due-diligence assistant that cites its sources and an
investment-memo generator, both kept separate from the deterministic calculations.
