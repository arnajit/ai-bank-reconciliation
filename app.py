"""Streamlit interface for the AI Bank Reconciliation Tool.

Run with:  streamlit run app.py
"""

import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from llm import categorise
from reconcile import check_running_balance, reconcile
from report import build_excel, matches_table, summary_table

load_dotenv()
SAMPLE = Path(__file__).parent / "sample_data"
DATASETS = {
    "Simple sample (16 bank lines)": SAMPLE,
    "Messy sample (Q3 2026, ~300 bank lines)": SAMPLE / "messy",
    "Upload my own files": None,
}

st.set_page_config(page_title="AI Bank Reconciliation", page_icon="🏦", layout="wide")
st.title("🏦 AI Bank Reconciliation")
st.caption("Match a bank statement against your invoice ledger, flag exceptions, "
           "and explain every rupee of difference.")

# ---------------------------------------------------------------- inputs
with st.sidebar:
    st.header("1. Load data")
    choice = st.radio("Data", list(DATASETS), label_visibility="collapsed",
                      help="The simple sample shows each case once. The messy sample is a "
                           "full quarter exported the way real banks and accounting "
                           "software export it: different column names, day-first dates, "
                           "debit/credit columns, blank rows and messy narrations.")
    folder = DATASETS[choice]
    ledger_file = bank_file = None
    if folder is None:
        ledger_file = st.file_uploader("Invoice ledger (CSV)", type="csv")
        bank_file = st.file_uploader("Bank statement (CSV)", type="csv")
        st.caption("Common column names are recognised automatically, e.g. Date / Txn Date, "
                   "Narration / Description, Amount or Withdrawal + Deposit. "
                   "Dates can be 2026-11-02 or 02-11-2026.")

    st.header("2. AI categorisation")
    has_key = bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY"))
    use_llm = st.checkbox("Use LLM for unmatched bank items", value=has_key, disabled=not has_key)
    if not has_key:
        st.caption("No LLM API key found, so keyword rules will be used. "
                   "Add ANTHROPIC_API_KEY or OPENAI_API_KEY to .env to enable the LLM.")

    run = st.button("Reconcile", type="primary", use_container_width=True)

if folder is not None:
    ledger_df = pd.read_csv(folder / "ledger.csv")
    bank_df = pd.read_csv(folder / "bank_statement.csv")
elif ledger_file and bank_file:
    ledger_df = pd.read_csv(ledger_file)
    bank_df = pd.read_csv(bank_file)
else:
    ledger_df = bank_df = None

if ledger_df is None:
    st.info("Upload both CSV files in the sidebar, or pick one of the sample datasets.")
    st.stop()

with st.expander("Preview input data"):
    left, right = st.columns(2)
    left.subheader("Ledger")
    left.dataframe(ledger_df, hide_index=True, use_container_width=True)
    right.subheader("Bank statement")
    right.dataframe(bank_df, hide_index=True, use_container_width=True)

if run:
    st.session_state["ran"] = choice
if st.session_state.get("ran") != choice:
    st.stop()

# ---------------------------------------------------------------- run
try:
    result = reconcile(ledger_df, bank_df)
    balance = check_running_balance(bank_df)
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

if balance["checked"]:
    if balance["breaks"]:
        st.warning(f"Running balance breaks at {len(balance['breaks'])} row(s). The statement "
                   "may be missing or duplicating transactions.")
        st.dataframe(pd.DataFrame(balance["breaks"]), hide_index=True)
    else:
        st.caption(f"✓ Running balance verified on all {balance['rows']} bank rows.")

st.dataframe(summary_table(summary), hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- AI status
if categorised:
    st.header("Bank-only transactions")
    used_llm = any(r["source"] == "LLM" for r in categorised)
    unresolved = sum(r["needs_review"] for r in categorised)
    if used_llm:
        st.success(f"The LLM categorised {len(categorised)} bank-only transactions. "
                   f"{unresolved} still need manual review.")
    else:
        st.info(f"**AI is off,** so these {len(categorised)} transactions were categorised with "
                f"simple keyword rules. {unresolved} could not be categorised at all and are "
                "marked *Other* for manual review. With an LLM API key, the app sends them to "
                "the LLM instead, which reads the narration's meaning rather than just "
                "looking for keywords.")

    answer_key = (folder / "expected_bank_only.csv") if folder is not None else None
    if answer_key is not None and answer_key.exists():
        key = pd.read_csv(answer_key, dtype=str).fillna("").set_index("txn_id")
        compare = pd.DataFrame([{
            "txn_id": r["txn_id"],
            "description": r["description"],
            "amount": r["amount"],
            "app's category": r["category"],
            "correct category": key.loc[r["txn_id"], "correct_category"]
            if r["txn_id"] in key.index else "",
        } for r in categorised])
        compare["correct?"] = compare["app's category"] == compare["correct category"]
        right = int(compare["correct?"].sum())
        st.metric("Correctly categorised (checked against the answer key)",
                  f"{right} of {len(compare)}")
        wrong = compare[~compare["correct?"]]
        if len(wrong):
            label = "the LLM" if used_llm else "keyword rules"
            with st.expander(f"Where {label} got it wrong ({len(wrong)})", expanded=not used_llm):
                if not used_llm:
                    st.caption("Typical keyword-rule failures: abbreviations they don't know "
                               "(CHRGS, MAINT CHGS), merchants they can't recognise (RAZORPAY, "
                               "AIRTEL, HDFC ERGO), and words hidden inside other words "
                               "(\"CURRENT\" contains \"rent\", \"GST\" read as a bank charge, "
                               "\"INT'L\" read as interest).")
                st.dataframe(wrong.drop(columns="correct?"), hide_index=True,
                             use_container_width=True)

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
