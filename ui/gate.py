"""Link-only access for the hosted demo.

The hosted app opens only when the URL carries the right key (?k=...). Only the SHA-256
hash of the key is stored (config/access.json), so the repository can stay public without
revealing the key. Local runs (localhost) are never gated.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path

import streamlit as st

ACCESS_PATH = Path(__file__).resolve().parents[1] / "config" / "access.json"
_LOCAL = ("localhost", "127.0.0.1", "[::1]")


def key_hash(path: Path = ACCESS_PATH) -> str | None:
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("sha256") or None
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def is_valid(key: str | None, expected_hash: str | None) -> bool:
    if not key or not expected_hash:
        return False
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return hmac.compare_digest(digest, expected_hash)


def gate_required(host: str | None, expected_hash: str | None) -> bool:
    if not expected_hash or not host:
        return False
    return not host.strip().lower().startswith(_LOCAL)


def _host() -> str | None:
    if os.environ.get("NORDIQ_FORCE_GATE") == "1":  # preview the gate locally
        return "gate-preview"
    try:
        return st.context.headers.get("Host")
    except Exception:
        return None


LANDING = """
<div style="max-width:520px;margin:18vh auto 0 auto;text-align:center">
  <div style="font-weight:700;letter-spacing:.32em;font-size:1.3rem;color:#e8eaed">NORDIQ</div>
  <div style="font-size:.7rem;letter-spacing:.2em;color:#9c9c9c;margin-top:4px">NORDIC M&amp;A INTELLIGENCE</div>
  <div style="margin-top:2.2rem;font-size:1.05rem;color:#e8eaed">Private demo</div>
  <div style="margin-top:.6rem;font-size:.88rem;color:#9c9c9c;line-height:1.5">
    This demo is shared by link only. Open the full link exactly as you received it.
  </div>
</div>
"""


def enforce() -> None:
    """Stop the script with a neutral landing page unless the visitor has the key."""
    expected = key_hash()
    if not gate_required(_host(), expected):
        return
    supplied = st.query_params.get("k")
    if is_valid(supplied, expected):
        st.session_state["nq_access"] = supplied
    key = st.session_state.get("nq_access")
    if key and is_valid(key, expected):
        if st.query_params.get("k") != key:
            st.query_params["k"] = key  # keep it in the URL so reloads and copied links work
        return
    st.markdown(LANDING, unsafe_allow_html=True)
    st.stop()
