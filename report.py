"""Build the downloadable Excel reconciliation report."""

import io

import pandas as pd


def summary_table(summary: dict) -> pd.DataFrame:
    e = summary["explained"]
    rows = [
        ("Ledger total", summary["ledger_total"]),
        ("Bank total", summary["bank_total"]),
        ("Difference (ledger - bank)", summary["difference"]),
        ("", None),
        ("Explained by:", None),
        ("  Outstanding ledger entries (not yet in bank)", e["outstanding_in_ledger"]),
        ("  Duplicate ledger entries", e["duplicate_ledger_entries"]),
        ("  Short / over payments", e["payment_differences"]),
        ("  Bank-only items (charges, interest, refunds)", e["bank_only_items"]),
        ("Total explained", summary["explained_difference"]),
        ("Fully explained", "Yes" if summary["fully_explained"] else "No"),
    ]
    return pd.DataFrame(rows, columns=["Item", "Amount"])


def matches_table(result) -> pd.DataFrame:
    rows = [{**m, "txn_ids": ", ".join(m["txn_ids"])} for m in result.matches]
    return pd.DataFrame(rows, columns=[
        "entry_id", "txn_ids", "match_type", "ledger_amount", "bank_amount", "similarity"])


def build_excel(result, categorised: list) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        summary_table(result.summary()).to_excel(writer, sheet_name="Summary", index=False)
        matches_table(result).to_excel(writer, sheet_name="Matched", index=False)
        pd.DataFrame(result.review).to_excel(writer, sheet_name="Needs review", index=False)
        pd.DataFrame(result.duplicates).to_excel(writer, sheet_name="Duplicates", index=False)
        outstanding = result.outstanding.copy()
        outstanding["date"] = outstanding["date"].dt.date
        outstanding.to_excel(writer, sheet_name="Outstanding", index=False)
        pd.DataFrame(categorised).to_excel(writer, sheet_name="Bank only", index=False)
    return buffer.getvalue()
