"""Streamlit interface for the AI Bank Reconciliation Tool.

Run with:  streamlit run app.py
"""

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from llm import (PROVIDERS, available_models, categorise, config_from_env, friendly_error,
                 rule_based_category)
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

def show_ai_guide():
    """Shown until the visitor adds a key, so they know how to try the AI step."""
    with st.container(border=True):
        st.markdown("#### 🤖 See the AI in action: get a free API key in about a minute")
        left, right = st.columns(2)
        left.markdown(
            "**Recommended: Google Gemini (free)**\n"
            "1. Go to **[aistudio.google.com/apikey](https://aistudio.google.com/apikey)**\n"
            "2. Sign in with any Google account\n"
            "3. Click **Create API key** and copy it (no credit card needed)\n"
            "4. In the sidebar, keep **Google Gemini** selected, paste the key\n"
            "5. Choose **Messy sample** and click **Reconcile**")
        right.markdown(
            "**Alternative: Groq (free)**\n"
            "1. Go to **[console.groq.com/keys](https://console.groq.com/keys)**\n"
            "2. Sign up and click **Create API Key**\n"
            "3. In the sidebar, choose **Groq**, paste the key and run\n\n"
            "**What you'll see:** keyword rules and the LLM scored side by side on 39 messy "
            "bank narrations, with the LLM's reasons and suggested invoice matches.")
        st.caption("Without a key the app still works fully, using keyword rules for the "
                   "bank-only items.")


RECOMMENDED = "Google Gemini (free tier)"
NO_AI = "Keyword rules only (no AI)"


def provider_label(name):
    if name == RECOMMENDED:
        return "Google Gemini — free, recommended"
    if name == "Groq (free tier)":
        return "Groq — free"
    return name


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
    server_config = config_from_env()
    llm_config = None
    if server_config:
        use_llm = st.checkbox("Use LLM for unmatched bank items", value=True)
        llm_config = server_config if use_llm else None
    else:
        provider = st.selectbox("Provider", list(PROVIDERS) + [NO_AI], index=0,
                                format_func=provider_label,
                                help="Gemini and Groq both have free tiers. Gemini is "
                                     "recommended: it takes about a minute to get a key.")
        if provider in PROVIDERS:
            preset = PROVIDERS[provider]
            name = provider.split(" (")[0]
            if preset.get("free"):
                st.markdown(f"**Get a free {name} key:** [{preset['key_url']}]"
                            f"({preset['key_url']})")
                st.markdown("\n".join(f"{i}. {step}" for i, step in
                                      enumerate(preset["steps"], 1)))
            else:
                st.markdown(f"[Get a {name} API key ↗]({preset['key_url']}) (paid)")
            api_key = st.text_input("API key", type="password", placeholder="Paste your key here",
                                    help="Used only to send this run's unmatched bank lines to "
                                         "the provider. Not saved, logged or shared.").strip()
            if api_key:
                # Ask the provider which models this key can use. This also checks the key.
                lists = st.session_state.setdefault("model_lists", {})
                list_key = (preset["base_url"],
                            hashlib.sha256(api_key.encode()).hexdigest())
                if list_key not in lists:
                    with st.spinner(f"Checking key and loading {name} models..."):
                        try:
                            lists[list_key] = available_models({**preset, "api_key": api_key})
                        except Exception as exc:
                            lists[list_key] = friendly_error(exc)
                models = lists[list_key]
                if isinstance(models, list) and models:
                    model = st.selectbox(
                        "Model", models, index=0,
                        help=f"Loaded live from {name} for your key, best first. If the chosen "
                             "model is busy or unavailable, the app switches to the next one "
                             "automatically.")
                    st.success(f"Key works ({len(models)} models available). "
                               "Click **Reconcile** to run with AI.")
                else:
                    if isinstance(models, str):
                        lists.pop(list_key)  # don't remember failures; retry next time
                        st.error(f"Couldn't check the key: {models}")
                    model = st.text_input("Model", value=preset["model"],
                                          help="The model list couldn't be loaded, so type a "
                                               "model name.")
                llm_config = {**preset, "api_key": api_key, "model": model.strip()}
            else:
                st.caption("No key yet, so keyword rules will be used.")
            st.caption("🔒 Your key stays in this browser session and is sent only to "
                       f"{name}. Bank-only narrations and amounts are sent with it, so use "
                       "sample data or non-sensitive files.")
        use_llm = llm_config is not None

    run = st.button("Reconcile", type="primary", use_container_width=True)

if not use_llm:
    show_ai_guide()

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

# Streamlit reruns the script on every click, so LLM results are cached for the
# session; the same data + provider + model + key never triggers a second call.
cache_key = (
    hashlib.sha256(pd.util.hash_pandas_object(result.bank_only, index=False).values).hexdigest(),
    (llm_config or {}).get("base_url"), (llm_config or {}).get("model"),
    hashlib.sha256((llm_config or {}).get("api_key", "").encode()).hexdigest(),
)
llm_cache = st.session_state.setdefault("llm_cache", {})
if cache_key in llm_cache:
    categorised = llm_cache[cache_key]
else:
    with st.spinner("Categorising unmatched bank transactions..."):
        categorised = categorise(result.bank_only, result.outstanding,
                                 use_llm=use_llm, config=llm_config)
    if not any("LLM unavailable" in r["reason"] for r in categorised):
        llm_cache[cache_key] = categorised  # failed calls are retried, not cached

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
        model_used = next(r["model"] for r in categorised if r["source"] == "LLM")
        st.success(f"The LLM (**{model_used}**) categorised "
                   f"{sum(r['source'] == 'LLM' for r in categorised)} of {len(categorised)} "
                   f"bank-only transactions. {unresolved} still need manual review.")
        if llm_config and model_used != llm_config.get("model"):
            st.caption(f"{llm_config.get('model')} was busy or unavailable, so the app "
                       f"switched to {model_used} automatically.")
    elif not llm_config:
        st.info(f"**AI is off,** so these {len(categorised)} transactions were categorised with "
                f"simple keyword rules. {unresolved} could not be categorised at all and are "
                "marked *Other* for manual review. To send them to an LLM instead, get a free "
                "Google Gemini key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey), "
                "paste it in the sidebar and click **Reconcile** again.")

    llm_errors = {r["reason"] for r in categorised if "LLM unavailable" in r["reason"]}
    if llm_errors:
        st.warning("The LLM request failed, so keyword rules were used instead: "
                   + next(iter(llm_errors)).split("LLM unavailable: ")[-1].rstrip(")"))

    answer_key = (folder / "expected_bank_only.csv") if folder is not None else None
    key = None
    if answer_key is not None and answer_key.exists():
        key = pd.read_csv(answer_key, dtype=str).fillna("").set_index("txn_id")

    compare = pd.DataFrame([{
        "txn_id": r["txn_id"],
        "description": r["description"],
        "amount": r["amount"],
        "keyword rules": rule_based_category(r["description"]),
        **({"LLM": r["category"], "LLM suggested match": r["suggested_entry_id"] or "",
            "LLM reason": r["reason"]} if used_llm else {}),
        **({"correct": key.loc[r["txn_id"], "correct_category"]}
           if key is not None and r["txn_id"] in key.index else {}),
    } for r in categorised])

    if "correct" in compare.columns:
        cols = st.columns(2 if used_llm else 1)
        rules_right = int((compare["keyword rules"] == compare["correct"]).sum())
        cols[0].metric("Keyword rules: correct (vs answer key)",
                       f"{rules_right} of {len(compare)}")
        if used_llm:
            llm_right = int((compare["LLM"] == compare["correct"]).sum())
            cols[1].metric("LLM: correct (vs answer key)", f"{llm_right} of {len(compare)}",
                           delta=f"{llm_right - rules_right:+d} vs rules")

    if used_llm:
        st.caption("Side by side: what keyword rules guess and what the LLM decided.")
        st.dataframe(compare, hide_index=True, use_container_width=True)
    elif "correct" in compare.columns:
        wrong = compare[compare["keyword rules"] != compare["correct"]]
        if len(wrong):
            with st.expander(f"Where keyword rules got it wrong ({len(wrong)})", expanded=True):
                st.caption("Typical keyword-rule failures: abbreviations they don't know "
                           "(CHRGS, MAINT CHGS), merchants they can't recognise (RAZORPAY, "
                           "AIRTEL, HDFC ERGO), and words hidden inside other words "
                           "(\"CURRENT\" contains \"rent\", \"GST\" read as a bank charge, "
                           "\"INT'L\" read as interest). Paste a free Gemini key in the sidebar "
                           "to see how an LLM handles the same lines.")
                st.dataframe(wrong, hide_index=True, use_container_width=True)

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
