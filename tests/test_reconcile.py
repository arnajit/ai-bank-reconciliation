"""Tests for the reconciliation engine, using the sample data.

Run with:  pytest
"""

from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reconcile import reconcile, similarity  # noqa: E402
from llm import categorise, parse_llm_json, validate, rule_based_category  # noqa: E402
from report import build_excel  # noqa: E402

DATA = ROOT / "sample_data"


@pytest.fixture(scope="module")
def result():
    ledger = pd.read_csv(DATA / "ledger.csv")
    bank = pd.read_csv(DATA / "bank_statement.csv")
    return reconcile(ledger, bank)


def match_for(result, entry_id):
    return next(m for m in result.matches if m["entry_id"] == entry_id)


# ---- matching passes -------------------------------------------------------
@pytest.mark.parametrize("entry_id,txn_id", [
    ("L001", "B001"), ("L002", "B002"), ("L003", "B003"), ("L004", "B004"), ("L011", "B009"),
])
def test_exact_matches(result, entry_id, txn_id):
    m = match_for(result, entry_id)
    assert m["match_type"] == "exact" and m["txn_ids"] == [txn_id]


@pytest.mark.parametrize("entry_id,txn_id", [("L005", "B005"), ("L006", "B006")])
def test_late_payments_match_within_date_window(result, entry_id, txn_id):
    m = match_for(result, entry_id)
    assert m["match_type"] == "date_window" and m["txn_ids"] == [txn_id]


@pytest.mark.parametrize("entry_id,txn_id", [("L007", "B010"), ("L008", "B011")])
def test_typos_caught_by_fuzzy_match(result, entry_id, txn_id):
    m = match_for(result, entry_id)
    assert m["match_type"] == "fuzzy" and m["txn_ids"] == [txn_id]


def test_split_payment(result):
    m = match_for(result, "L009")
    assert m["match_type"] == "split"
    assert sorted(m["txn_ids"]) == ["B007", "B012"]
    assert m["bank_amount"] == m["ledger_amount"] == 50000


# ---- exceptions ------------------------------------------------------------
def test_short_payment_flagged_for_review(result):
    assert len(result.review) == 1
    r = result.review[0]
    assert (r["entry_id"], r["txn_id"], r["difference"]) == ("L010", "B008", 50.0)


def test_duplicate_ledger_entry(result):
    assert result.duplicates == [{"entry_id": "L012", "duplicate_of": "L011", "amount": -3200.0}]


def test_unpaid_invoice_is_outstanding(result):
    assert list(result.outstanding["entry_id"]) == ["L013"]


def test_bank_only_transactions(result):
    assert list(result.bank_only["txn_id"]) == ["B013", "B014", "B015", "B016"]


def test_every_ledger_entry_accounted_for_once(result):
    seen = [m["entry_id"] for m in result.matches]
    seen += [r["entry_id"] for r in result.review]
    seen += [d["entry_id"] for d in result.duplicates]
    seen += list(result.outstanding["entry_id"])
    assert sorted(seen) == [f"L{i:03d}" for i in range(1, 14)]


# ---- the totals must reconcile to the rupee ---------------------------------
def test_difference_fully_explained(result):
    s = result.summary()
    assert s["difference"] == pytest.approx(9464.70)
    assert s["explained_difference"] == pytest.approx(9464.70)
    assert s["fully_explained"]


def test_matches_expected_results_file(result):
    expected = pd.read_csv(DATA / "expected_results.csv", dtype=str).fillna("")
    for row in expected.itertuples():
        if row.match_type in ("exact", "date_window", "fuzzy", "split"):
            m = match_for(result, row.ledger_id)
            assert m["match_type"] == row.match_type
            assert sorted(m["txn_ids"]) == sorted(row.bank_txn_ids.split(";"))


# ---- similarity ------------------------------------------------------------
def test_similarity_handles_typos_and_formatting():
    row = {"party": "Singh Logistics", "reference": "INV-1005"}
    assert similarity(row, "NEFT CR-SINGH LOGISTCS-INV-1O05") >= 0.8
    assert similarity(row, "SALARY TRANSFER NOV-26") < 0.8


# ---- LLM layer: validation and fallback ------------------------------------
def test_parse_llm_json_strips_code_fences():
    reply = '```json\n[{"txn_id": "B014", "category": "Bank charges"}]\n```'
    assert parse_llm_json(reply)[0]["txn_id"] == "B014"


def test_validate_rejects_unknown_ids_and_categories():
    items = [
        {"txn_id": "B014", "category": "Bank charges", "suggested_entry_id": "L999"},
        {"txn_id": "B999", "category": "Bank charges"},
        {"txn_id": "B016", "category": "Made up category"},
    ]
    valid = validate(items, {"B014", "B016"}, {"L013"})
    assert list(valid) == ["B014"]
    assert valid["B014"]["suggested_entry_id"] is None


@pytest.mark.parametrize("text,category", [
    ("SMS ALERT CHARGES Q3", "Bank charges"),
    ("NEFT CHARGES INCL GST", "Bank charges"),
    ("INT.PD:SB A/C 01-11 TO 30-11", "Interest income"),
    ("UPI CR 98XXXXXX21 REFUND", "Refund"),
])
def test_rule_based_fallback(text, category):
    assert rule_based_category(text) == category


def test_categorise_without_llm_uses_rules(result):
    rows = categorise(result.bank_only, result.outstanding, use_llm=False)
    assert [r["category"] for r in rows] == ["Refund", "Bank charges", "Bank charges", "Interest income"]
    assert all(r["source"] == "Rules" for r in rows)


def test_excel_report_builds(result):
    rows = categorise(result.bank_only, result.outstanding, use_llm=False)
    data = build_excel(result, rows)
    sheets = pd.read_excel(pd.io.common.BytesIO(data), sheet_name=None)
    assert set(sheets) == {"Summary", "Matched", "Needs review", "Duplicates", "Outstanding", "Bank only"}
