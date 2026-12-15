@echo off
REM One-click local start on Windows: creates .venv on first run, then launches NORDIQ.
if not exist .venv (
  py -m venv .venv
  .venv\Scripts\python.exe -m pip install --upgrade pip
  .venv\Scripts\python.exe -m pip install -r requirements-dev.txt
)
.venv\Scripts\python.exe -m streamlit run app.py
