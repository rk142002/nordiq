import html
import os

import streamlit as st

from engine import ai_agent
from ui import state, theme

df, meta, _ = state.dataset()
theme.page_header("05 · Ask NORDIQ", "Ask the deal database",
                  "Plain-English questions answered by the app's own engine. The model chooses the analysis; "
                  "every number is computed by NORDIQ, and the working is shown.", meta)

LIMIT = 15
EXAMPLES = [
    "Which sectors had the most cross-border deals, and what was their median deal value?",
    "Do acquirers in the top RPR quintile do better after the deal than those in the bottom quintile?",
    "Regress PM abnormal OROA on RPR with pre-deal OROA, size and leverage controls and year fixed effects.",
    "What IRR does a 9x entry with 4x leverage give, and what is the highest entry multiple for a 20% IRR?",
    "Find comparables for a EUR 50m acquisition of a private Swedish technology company.",
]


def _secret(name: str):
    try:
        v = st.secrets.get(name)
    except Exception:
        v = None
    return v or os.environ.get(name)


def show_steps(steps) -> None:
    if not steps:
        return
    with st.expander(f"How this was computed · {len(steps)} step{'s' if len(steps) > 1 else ''}"):
        for i, s in enumerate(steps, 1):
            st.markdown(f"**{i}. `{s.tool}`**")
            if s.tool == "query_deals":
                st.code(s.input.get("sql", ""), language="sql")
            else:
                st.json(s.input, expanded=False)
            if s.table is not None:
                st.dataframe(s.table.head(25), hide_index=True)
            else:
                st.code(s.output[:2000], language="json" if s.output.lstrip().startswith("{") else None)


# ------------------------------------------------------------------ guards
if not meta.synthetic:
    st.warning("Ask NORDIQ is disabled on the private dataset: licensed LSEG data is never sent to an "
               "external AI service. Switch to the demo dataset in the sidebar to use it.")
    st.stop()

api_key = _secret("ANTHROPIC_API_KEY")
model = _secret("NORDIQ_MODEL") or ai_agent.DEFAULT_MODEL

if not api_key:
    st.markdown(
        f"<div class='nq-kpi' style='padding:1rem 1.2rem;margin-bottom:1rem'>"
        f"<div class='nq-kpi-label'>Status</div><div style='font-size:1.1rem;font-weight:650;color:{theme.TEXT};"
        f"margin:.2rem 0'>The AI analyst is switched off in this deployment</div>"
        f"<div class='nq-note'>The owner enables it by adding an <code>ANTHROPIC_API_KEY</code> to the app's secrets. "
        f"Below is the deterministic half of the system, running live: the tool call the analyst would make "
        f"for the first example question.</div></div>", unsafe_allow_html=True)
    theme.section("How it works")
    steps = [("1", "You ask", "a question in plain language."),
             ("2", "The model plans", "and picks a tool: SQL, quintiles, regression, comparables or the LBO."),
             ("3", "NORDIQ computes", "with the same tested engine as the rest of the app."),
             ("4", "The model writes up", "only numbers it received, and the working is shown.")]
    cols = st.columns(4)
    for col, (n, a, b) in zip(cols, steps):
        col.markdown(f"<div class='nq-kpi'><div style='color:{theme.S1};font-weight:700'>{n}</div>"
                     f"<div style='color:{theme.TEXT};font-weight:600;margin:.2rem 0'>{a}</div>"
                     f"<div class='nq-note'>{b}</div></div>", unsafe_allow_html=True)
    theme.section("Live example of the working")
    sql = ("SELECT sector, COUNT(*) AS cross_border_deals,\n       ROUND(MEDIAN(deal_value_eur_m), 1) AS "
           "median_value_eur_m\nFROM deals\nWHERE cross_border\nGROUP BY sector\nORDER BY cross_border_deals DESC")
    st.markdown(f"*{html.escape(EXAMPLES[0])}*")
    st.code(sql, language="sql")
    out, table = ai_agent.dispatch("query_deals", {"sql": sql}, df)
    if table is not None:
        st.dataframe(table, hide_index=True)
    theme.note("Demo mode: synthetic data.")
    st.stop()


# ------------------------------------------------------------------ chat
@st.cache_resource(show_spinner=False)
def _client(key: str):
    import anthropic
    return anthropic.Anthropic(api_key=key)


chat = st.session_state.setdefault("nq_chat", [])
if not chat:
    theme.section("Try one of these")
    cols = st.columns(len(EXAMPLES))
    for i, (col, q) in enumerate(zip(cols, EXAMPLES)):
        if col.button(q, key=f"ex{i}", width="stretch"):
            st.session_state["nq_pending"] = q
            st.rerun()

for turn in chat:
    with st.chat_message("user"):
        st.markdown(turn["q"])
    with st.chat_message("assistant"):
        st.markdown(turn["a"])
        show_steps(turn["steps"])

typed = st.chat_input("Ask about Nordic deals, post-deal performance or a deal case…")
question = typed or st.session_state.pop("nq_pending", None)
if question:
    if len(chat) >= LIMIT:
        st.warning(f"This demo answers up to {LIMIT} questions per session.")
    else:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            history = []
            for t in chat[-3:]:
                history += [{"role": "user", "content": t["q"]}, {"role": "assistant", "content": t["a"]}]
            try:
                with st.spinner("Analysing…"):
                    ans = ai_agent.ask(question, df, meta.synthetic, _client(api_key), model, history=history)
                st.markdown(ans.text)
                show_steps(ans.steps)
                chat.append({"q": question, "a": ans.text, "steps": ans.steps})
            except Exception as exc:
                st.error(f"The AI service could not answer ({type(exc).__name__}). Try again in a moment.")

if chat:
    c1, c2 = st.columns([1, 5])
    if c1.button("Clear conversation"):
        st.session_state["nq_chat"] = []
        st.rerun()
    c2.caption(f"{len(chat)} of {LIMIT} questions used · answers written by Claude ({model}) from NORDIQ's tool "
               "results · demo data is synthetic")
