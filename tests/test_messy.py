"""Tests on the messy sample: real-world formats, a full quarter of data,
and the gap between keyword rules and correct categories.

Run with:  pytest
"""

from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reconcile import check_running_balance, load_bank, load_ledger, reconcile  # noqa: E402
from llm import categorise  # noqa: E402
from report import build_excel  # noqa: E402

MESSY = ROOT / "sample_data" / "messy"


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(MESSY / "ledger.csv"), pd.read_csv(MESSY / "bank_statement.csv")


@pytest.fixture(scope="module")
def result(raw):
    return reconcile(*raw)


# ---- loading real-world formats ---------------------------------------------
def test_bank_export_columns_are_recognised(raw):
    bank = load_bank(raw[1])
    assert list(bank.columns[:4]) == ["txn_id", "date", "description", "amount"]
    assert bank["txn_id"].iloc[0] == "B0001"  # generated when the export has none


def test_blank_rows_are_dropped(raw):
    assert raw[1].isna().all(axis=1).sum() >= 2
    assert len(load_bank(raw[1])) == len(raw[1].dropna(how="all"))


def test_debit_and_credit_columns_become_signed_amounts(raw):
    bank = load_bank(raw[1])
    rent = bank[bank["description"].str.contains("GUPTA PROPERTIES")].iloc[0]
    assert rent["amount"] == -85000.0


def test_day_first_dates_and_formatted_amounts(raw):
    ledger = load_ledger(raw[0])
    assert ledger["date"].min() == pd.Timestamp("2026-07-01")
    assert ledger["date"].max() <= pd.Timestamp("2026-09-30")
    assert ledger["amount"].dtype.kind == "f"


def test_simple_iso_format_still_works():
    simple = ROOT / "sample_data"
    bank = load_bank(pd.read_csv(simple / "bank_statement.csv"))
    assert bank["date"].iloc[0] == pd.Timestamp("2026-11-02")


def test_running_balance_verified(raw):
    check = check_running_balance(raw[1])
    assert check["checked"] and check["breaks"] == []


def test_running_balance_break_is_detected(raw):
    tampered = raw[1].dropna(how="all").drop(index=raw[1].dropna(how="all").index[10])
    assert len(check_running_balance(tampered)["breaks"]) == 1


# ---- matching against the answer key ----------------------------------------
def test_every_ledger_entry_matches_answer_key(result):
    got = {}
    for m in result.matches:
        got[m["entry_id"]] = (sorted(m["txn_ids"]), "matched", m["match_type"])
    for r in result.review:
        got[r["entry_id"]] = ([r["txn_id"]], "review", "amount_difference")
    for d in result.duplicates:
        got[d["entry_id"]] = ([], "flagged", "duplicate")
    for e in result.outstanding["entry_id"]:
        got[e] = ([], "unmatched_ledger", "outstanding")

    expected = pd.read_csv(MESSY / "expected_matches.csv", dtype=str).fillna("")
    assert len(got) == len(expected)
    for row in expected.itertuples():
        txns = sorted(t for t in row.bank_txn_ids.split(";") if t)
        assert got[row.ledger_id] == (txns, row.status, row.match_type), row.ledger_id


def test_bank_only_lines_match_answer_key(result):
    key = pd.read_csv(MESSY / "expected_bank_only.csv", dtype=str)
    assert set(result.bank_only["txn_id"]) == set(key["txn_id"])


def test_difference_fully_explained(result):
    assert result.summary()["fully_explained"]


# ---- keyword rules versus the correct answers -------------------------------
def test_keyword_rules_miss_most_messy_narrations(result):
    """Documents why the LLM step exists: rules get only a few right."""
    key = pd.read_csv(MESSY / "expected_bank_only.csv", dtype=str).set_index("txn_id")
    rows = categorise(result.bank_only, result.outstanding, use_llm=False)
    correct = sum(r["category"] == key.loc[r["txn_id"], "correct_category"] for r in rows)
    assert correct < len(rows) / 2
    assert sum(r["needs_review"] for r in rows) > 0


@pytest.mark.parametrize("narration,wrong_guess", [
    ("TRF TO CURRENT A/C XX7781", "Rent"),      # "current" contains "rent"
    ("GST PMT CPIN", "Bank charges"),           # GST matched the charges rule
    ("NEFT DR-PRINTWELL INT'L-ADV", "Interest income"),
])
def test_known_keyword_rule_mistakes(result, narration, wrong_guess):
    rows = categorise(result.bank_only, result.outstanding, use_llm=False)
    row = next(r for r in rows if r["description"].startswith(narration))
    assert row["category"] == wrong_guess


def test_excel_report_builds_for_large_data(result):
    rows = categorise(result.bank_only, result.outstanding, use_llm=False)
    sheets = pd.read_excel(pd.io.common.BytesIO(build_excel(result, rows)), sheet_name=None)
    assert len(sheets["Matched"]) == len(result.matches)
