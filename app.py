"""NORDIQ - Nordic M&A Intelligence.

Run:  streamlit run app.py
"""
import streamlit as st

from engine import data_loader
from ui import gate, state, theme

HAS_PRIVATE = data_loader.private_path() is not None

st.set_page_config(page_title="NORDIQ · Nordic M&A Intelligence", page_icon="assets/nordiq_icon.svg",
                   layout="wide", initial_sidebar_state="expanded" if HAS_PRIVATE else "collapsed")
theme.inject_css()
gate.enforce()  # hosted demo opens only with the link key; local runs are never gated
st.logo("assets/nordiq_wordmark.svg", size="large", icon_image="assets/nordiq_icon.svg")

nav = st.navigation([
    st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("views/overview.py", title="Overview", icon=":material/dashboard:"),
    st.Page("views/screener.py", title="Deal Screener", icon=":material/filter_alt:"),
    st.Page("views/performance.py", title="Performance", icon=":material/monitoring:"),
    st.Page("views/deal_lab.py", title="Deal Lab", icon=":material/calculate:"),
    st.Page("views/ask.py", title="Ask NORDIQ", icon=":material/forum:"),
], position="top")

with st.sidebar:
    if HAS_PRIVATE:
        st.radio("Dataset", [state.DEMO, state.PRIVATE], key="dataset_choice",
                 help="Private data are read from data/private/ on this computer only. "
                      "They are git-ignored and must never be deployed.")
    df, meta, checks = state.dataset()
    st.caption(f"{meta.n_rows:,} deals loaded · "
               f"{'synthetic demo' if meta.synthetic else 'private file'}")
    st.caption("Independent extension of a BSc thesis on Nordic M&A (Aalto University). "
               "All calculations are deterministic and unit-tested.")

nav.run()
