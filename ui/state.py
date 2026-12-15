"""Cached data access shared by all pages."""
from __future__ import annotations

import streamlit as st

from engine import data_loader, validation

DEMO, PRIVATE = "Demo (synthetic)", "Private (local thesis data)"


@st.cache_data(show_spinner=False)
def _load(source: str, path: str, mtime: float):
    df, meta = data_loader.load(source)
    checks = validation.validate(df)
    return df, meta, checks


def dataset():
    """Return (df, meta, checks) for the dataset chosen in the sidebar."""
    choice = st.session_state.get("dataset_choice", DEMO)
    priv = data_loader.private_path()
    if choice == PRIVATE and priv is not None:
        return _load("private", str(priv), priv.stat().st_mtime)
    p = data_loader.DEMO_PATH
    return _load("demo", str(p), p.stat().st_mtime)
