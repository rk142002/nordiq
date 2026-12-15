import hashlib
from pathlib import Path

from streamlit.testing.v1 import AppTest

from ui import gate

APP = str(Path(__file__).resolve().parents[1] / "app.py")
KEY = "test-key-123"
HASH = hashlib.sha256(KEY.encode()).hexdigest()


def test_is_valid():
    assert gate.is_valid(KEY, HASH)
    assert not gate.is_valid("wrong", HASH)
    assert not gate.is_valid(None, HASH)
    assert not gate.is_valid(KEY, None)


def test_gate_only_on_hosted_app():
    assert gate.gate_required("nordiq.streamlit.app", HASH)
    assert not gate.gate_required("localhost:8501", HASH)
    assert not gate.gate_required("127.0.0.1:8501", HASH)
    assert not gate.gate_required("nordiq.streamlit.app", None)
    assert not gate.gate_required(None, HASH)


def test_repo_stores_hash_not_key():
    stored = gate.key_hash()
    assert stored is None or (len(stored) == 64 and all(c in "0123456789abcdef" for c in stored))


def _gated_app(monkeypatch):
    monkeypatch.setattr(gate, "key_hash", lambda path=gate.ACCESS_PATH: HASH)
    monkeypatch.setattr(gate, "_host", lambda: "nordiq.streamlit.app")
    return AppTest.from_file(APP, default_timeout=60)


def test_without_key_shows_landing_only(monkeypatch):
    at = _gated_app(monkeypatch)
    at.query_params["k"] = "wrong"
    at.run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Private demo" in text
    assert "What the research found" not in text   # no page content rendered


def test_with_key_opens_app(monkeypatch):
    at = _gated_app(monkeypatch)
    at.query_params["k"] = KEY
    at.run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Private demo" not in text
    assert "What the research found" in text
