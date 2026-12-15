# Roadmap

## Done (v0.1)

- Overview, Deal Screener (with comparables and SQL), Performance analytics, Deal Lab (LBO)
- Synthetic demo dataset and private-data mode with thesis column mapping
- Data-integrity checks, 29 automated tests, CI on every push

## Next: v0.2 — AI research assistant

Goal: help with the first pass of due diligence without letting the model touch the numbers.

Design principles

1. Financial figures come only from `engine/` (deterministic). The model receives them as inputs and
   may not recompute them.
2. Every statement in the output is tagged **Fact (source)**, **Assumption**, **Uncertainty** or
   **Missing information**. Facts must cite a page or table in a document the user uploaded.
3. The model never receives licensed LSEG data. Only user-uploaded public documents (e.g. annual
   reports) and outputs computed in the app are sent.
4. API keys are read from `.streamlit/secrets.toml` (git-ignored) or the deployment's secret store.

Planned pages

- **AI Research** — upload an annual report (PDF); get a structured risk list and due-diligence
  questions with page citations.
- **Memo** — one-page preliminary investment memo assembled from the Deal Lab case, comparables and
  the AI Research output; exported as Markdown/PDF.

Build prompt used with Claude Code (for transparency):

```
Extend NORDIQ with a page views/ai_research.py and a module engine/research_ai.py.
Constraints: do not change engine/lbo.py, engine/analytics.py or existing tests.
- Accept a PDF upload, extract text page by page, and send only that text plus
  numbers computed by engine/ to the LLM API (key from st.secrets).
- Require structured JSON output: list of items with fields
  {type: fact|assumption|uncertainty|missing, text, source_page|null}.
- Reject and re-request any "fact" without a source_page; show the rest in a table.
- Add tests with a mocked API client: schema validation, rejection of uncited facts,
  and that no column from the private dataset is ever included in a request.
Run pytest after each step.
```
