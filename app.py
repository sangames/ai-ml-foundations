"""Findings page. Run with: streamlit run app.py"""

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from foundations.__main__ import ANALYSES  # noqa: E402

TITLES = {"insurance": "Health insurance", "loan": "Personal loans", "visa": "Work visas", "churn": "Bank customers who leave", "news": "Stock news"}

st.set_page_config(page_title="AI and ML foundations", layout="centered")
st.title("Five questions, answered with data")
st.caption("Coursework on teaching datasets. The numbers describe those datasets only.")

name = st.selectbox("Analysis", list(ANALYSES), format_func=TITLES.get)
st.subheader(ANALYSES[name].__doc__, anchor=False)
# A bare $ would start a formula.
st.markdown((ROOT / "reports" / f"{name}.md").read_text().replace("$", r"\$"))
with st.expander("All the numbers"):
    st.json(json.loads((ROOT / "reports" / f"{name}.json").read_text()))
