"""Streamlit interface for the AI Bank Reconciliation Tool.

Run with:  streamlit run app.py
"""

import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from llm import categorise
from reconcile import reconcile
from report import build_excel, matches_table, summary_table

load_dotenv()
SAMPLE = Path(__file__).parent / "sample_data"

st.set_page_config(page_title="AI Bank Reconciliation", page_icon="🏦", layout="wide")
st.title("🏦 AI Bank Reconciliation")
st.caption("Match a bank statement against your invoice ledger, flag exceptions, "
           "and explain every rupee of difference.")

# ---------------------------------------------------------------- inputs
with st.sidebar:
    st.header("1. Load data")
    use_sample = st.checkbox("Use sample data", value=True,
                             help="November 2026 sample with split payments, typos, "
                                  "a duplicate and bank charges built in.")
    ledger_file = bank_file = None
    if not use_sample:
        ledger_file = st.file_uploader("Invoice ledger (CSV)", type="csv")
        bank_file = st.file_uploader("Bank statement (CSV)", type="csv")
        st.caption("Ledger columns: entry_id, date, party, reference, description, amount  \n"
                   "Bank columns: txn_id, date, description, amount")

    st.header("2. AI categorisation")
    has_key = bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY"))
    use_llm = st.checkbox("Use LLM for unmatched bank items", value=has_key, disabled=not has_key)
    if not has_key:
        st.caption("No LLM API key found, so keyword rules will be used. "
                   "Add ANTHROPIC_API_KEY or OPENAI_API_KEY to .env to enable the LLM.")

    run = st.button("Reconcile", type="primary", use_container_width=True)

if use_sample:
    ledger_df = pd.read_csv(SAMPLE / "ledger.csv")
    bank_df = pd.read_csv(SAMPLE / "bank_statement.csv")
elif ledger_file and bank_file:
    ledger_df = pd.read_csv(ledger_file)
    bank_df = pd.read_csv(bank_file)
else:
    ledger_df = bank_df = None

if ledger_df is None:
    st.info("Upload both CSV files in the sidebar, or tick **Use sample data**.")
    st.stop()

with st.expander("Preview input data"):
    left, right = st.columns(2)
    left.subheader("Ledger")
    left.dataframe(ledger_df, hide_index=True, use_container_width=True)
    right.subheader("Bank statement")
    right.dataframe(bank_df, hide_index=True, use_container_width=True)

if run:
    st.session_state["ran"] = True
if not st.session_state.get("ran"):
    st.stop()

# ---------------------------------------------------------------- run
try:
    result = reconcile(ledger_df, bank_df)
except ValueError as exc:
    st.error(f"Could not read the files: {exc}")
    st.stop()

with st.spinner("Categorising unmatched bank transactions..."):
    categorised = categorise(result.bank_only, result.outstanding, use_llm=use_llm)

summary = result.summary()

# ---------------------------------------------------------------- summary
st.header("Summary")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Ledger total", f"₹{summary['ledger_total']:,.2f}")
c2.metric("Bank total", f"₹{summary['bank_total']:,.2f}")
c3.metric("Difference", f"₹{summary['difference']:,.2f}")
c4.metric("Matched entries", summary["matched_ledger_entries"])

if summary["fully_explained"]:
    st.success(f"The full difference of ₹{summary['difference']:,.2f} is explained.")
else:
    st.warning(f"₹{summary['difference'] - summary['explained_difference']:,.2f} "
               "of the difference is not explained. Check the data.")

st.dataframe(summary_table(summary), hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- details
tabs = st.tabs([
    f"Matched ({len(result.matches)})",
    f"Needs review ({len(result.review)})",
    f"Duplicates ({len(result.duplicates)})",
    f"Outstanding ({len(result.outstanding)})",
    f"Bank only ({len(categorised)})",
])
with tabs[0]:
    st.dataframe(matches_table(result), hide_index=True, use_container_width=True)
with tabs[1]:
    st.dataframe(pd.DataFrame(result.review), hide_index=True, use_container_width=True)
with tabs[2]:
    st.dataframe(pd.DataFrame(result.duplicates), hide_index=True, use_container_width=True)
with tabs[3]:
    st.dataframe(result.outstanding, hide_index=True, use_container_width=True)
with tabs[4]:
    st.dataframe(pd.DataFrame(categorised), hide_index=True, use_container_width=True)

st.download_button(
    "Download Excel report",
    data=build_excel(result, categorised),
    file_name="reconciliation_report.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    type="primary",
)
