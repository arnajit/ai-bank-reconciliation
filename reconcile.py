"""Bank reconciliation engine.

Matches a bank statement against an invoice ledger and explains every rupee
of difference between the two. Steps, in order:

  0. Duplicates   - identical ledger entries are flagged, only the first is kept
  1. Exact        - same amount, same date
  2. Date window  - same amount, within DATE_WINDOW_DAYS
  3. Fuzzy        - same amount, within FUZZY_WINDOW_DAYS, and the bank
                    narration resembles the ledger party name or reference
  4. Split        - two or more bank lines for the same party/reference that
                    add up to one ledger amount
  5. Short paid   - one bank line for the same party/reference with a small
                    amount difference, flagged for review

Whatever is left is either an outstanding ledger entry (not yet in the bank)
or a bank-only transaction (charges, interest, refunds), which llm.py
categorises.
"""

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import combinations
import re

import pandas as pd

DATE_WINDOW_DAYS = 5
FUZZY_WINDOW_DAYS = 15
SPLIT_WINDOW_DAYS = 30
SIMILARITY_THRESHOLD = 0.80
SHORT_PAYMENT_TOLERANCE = 0.05  # flag differences up to 5% of the invoice

LEDGER_COLUMNS = ["entry_id", "date", "party", "reference", "description", "amount"]
BANK_COLUMNS = ["txn_id", "date", "description", "amount"]


# ------------------------------------------------------------------ loading
def _check_columns(df: pd.DataFrame, required: list, name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {', '.join(missing)}")


def load_ledger(df: pd.DataFrame) -> pd.DataFrame:
    _check_columns(df, LEDGER_COLUMNS, "Ledger")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["amount"] = pd.to_numeric(df["amount"]).round(2)
    df["party"] = df["party"].fillna("").astype(str)
    df["reference"] = df["reference"].fillna("").astype(str)
    return df.reset_index(drop=True)


def load_bank(df: pd.DataFrame) -> pd.DataFrame:
    _check_columns(df, BANK_COLUMNS, "Bank statement")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["amount"] = pd.to_numeric(df["amount"]).round(2)
    df["description"] = df["description"].fillna("").astype(str)
    return df.reset_index(drop=True)


# --------------------------------------------------------------- similarity
def _compact(text: str) -> str:
    """Lowercase and drop everything except letters and digits."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def _best_window_ratio(target: str, text: str) -> float:
    """Best similarity of `target` against any same-length slice of `text`.

    Handles typos ("LOGISTCS") and formatting ("INV1004" vs "INV-1004")
    because both strings are compacted first.
    """
    target, text = _compact(target), _compact(text)
    if not target or not text:
        return 0.0
    if len(text) <= len(target):
        return SequenceMatcher(None, target, text).ratio()
    best = 0.0
    for size in (len(target) - 1, len(target), len(target) + 1):
        if size <= 0:
            continue
        for start in range(0, len(text) - size + 1):
            ratio = SequenceMatcher(None, target, text[start:start + size]).ratio()
            if ratio > best:
                best = ratio
    return best


def similarity(ledger_row, bank_description: str) -> float:
    """How strongly a bank narration points to a ledger entry (0 to 1)."""
    return max(
        _best_window_ratio(ledger_row["party"], bank_description),
        _best_window_ratio(ledger_row["reference"], bank_description),
    )


# ------------------------------------------------------------------- result
@dataclass
class ReconciliationResult:
    matches: list = field(default_factory=list)      # matched pairs and splits
    review: list = field(default_factory=list)       # short / over payments
    duplicates: list = field(default_factory=list)   # duplicate ledger entries
    outstanding: pd.DataFrame = None                 # ledger, not in bank
    bank_only: pd.DataFrame = None                   # bank, not in ledger
    ledger_total: float = 0.0
    bank_total: float = 0.0

    def summary(self) -> dict:
        outstanding = round(float(self.outstanding["amount"].sum()), 2)
        duplicates = round(sum(d["amount"] for d in self.duplicates), 2)
        differences = round(sum(r["difference"] for r in self.review), 2)
        bank_only = round(float(self.bank_only["amount"].sum()), 2)
        actual_gap = round(self.ledger_total - self.bank_total, 2)
        explained_gap = round(outstanding + duplicates + differences - bank_only, 2)
        return {
            "ledger_total": round(self.ledger_total, 2),
            "bank_total": round(self.bank_total, 2),
            "difference": actual_gap,
            "matched_ledger_entries": len(self.matches),
            "needs_review": len(self.review),
            "duplicates": len(self.duplicates),
            "outstanding_entries": len(self.outstanding),
            "bank_only_transactions": len(self.bank_only),
            "explained": {
                "outstanding_in_ledger": outstanding,
                "duplicate_ledger_entries": duplicates,
                "payment_differences": differences,
                "bank_only_items": -bank_only,
            },
            "explained_difference": explained_gap,
            "fully_explained": abs(actual_gap - explained_gap) < 0.01,
        }


# ------------------------------------------------------------------- engine
def reconcile(ledger: pd.DataFrame, bank: pd.DataFrame) -> ReconciliationResult:
    ledger = load_ledger(ledger)
    bank = load_bank(bank)
    result = ReconciliationResult(
        ledger_total=float(ledger["amount"].sum()),
        bank_total=float(bank["amount"].sum()),
    )

    open_ledger = set(ledger.index)
    open_bank = set(bank.index)

    # Step 0: duplicate ledger entries
    key_cols = ["date", "party", "reference", "amount"]
    for i in ledger.index[ledger.duplicated(subset=key_cols, keep="first")]:
        row = ledger.loc[i]
        original = ledger[(ledger[key_cols] == row[key_cols]).all(axis=1)].index[0]
        result.duplicates.append({
            "entry_id": row["entry_id"],
            "duplicate_of": ledger.loc[original, "entry_id"],
            "amount": float(row["amount"]),
        })
        open_ledger.discard(i)

    def record(li, bank_ids, match_type, score=None):
        result.matches.append({
            "entry_id": ledger.loc[li, "entry_id"],
            "txn_ids": [bank.loc[b, "txn_id"] for b in bank_ids],
            "match_type": match_type,
            "ledger_amount": float(ledger.loc[li, "amount"]),
            "bank_amount": round(float(bank.loc[list(bank_ids), "amount"].sum()), 2),
            "similarity": None if score is None else round(score, 2),
        })
        open_ledger.discard(li)
        for b in bank_ids:
            open_bank.discard(b)

    # Steps 1-3: one-to-one matches on equal amounts, strictest rule first
    def one_to_one(max_days, need_similarity, match_type):
        for li in sorted(open_ledger):
            lrow = ledger.loc[li]
            candidates = []
            for bi in open_bank:
                brow = bank.loc[bi]
                if brow["amount"] != lrow["amount"]:
                    continue
                days = abs((brow["date"] - lrow["date"]).days)
                if days > max_days:
                    continue
                score = similarity(lrow, brow["description"])
                if need_similarity and score < SIMILARITY_THRESHOLD:
                    continue
                candidates.append((days, -score, bi, score))
            if candidates:
                days, _, bi, score = min(candidates)
                record(li, [bi], match_type, score if need_similarity else None)

    one_to_one(0, False, "exact")
    one_to_one(DATE_WINDOW_DAYS, False, "date_window")
    one_to_one(FUZZY_WINDOW_DAYS, True, "fuzzy")

    # Steps 4-5: bank lines that clearly belong to a ledger entry by name/reference
    def related_bank_lines(lrow):
        lines = []
        for bi in open_bank:
            brow = bank.loc[bi]
            same_sign = (brow["amount"] > 0) == (lrow["amount"] > 0)
            days = abs((brow["date"] - lrow["date"]).days)
            if same_sign and days <= SPLIT_WINDOW_DAYS and \
                    similarity(lrow, brow["description"]) >= SIMILARITY_THRESHOLD:
                lines.append(bi)
        return sorted(lines)

    # Step 4: split payments
    for li in sorted(open_ledger):
        lrow = ledger.loc[li]
        lines = related_bank_lines(lrow)
        found = None
        for size in range(2, min(len(lines), 4) + 1):
            for combo in combinations(lines, size):
                if round(float(bank.loc[list(combo), "amount"].sum()), 2) == lrow["amount"]:
                    found = combo
                    break
            if found:
                break
        if found:
            record(li, list(found), "split")

    # Step 5: short or over payments, flagged for a human to review
    for li in sorted(open_ledger):
        lrow = ledger.loc[li]
        for bi in related_bank_lines(lrow):
            bank_amount = float(bank.loc[bi, "amount"])
            gap = round(float(lrow["amount"]) - bank_amount, 2)
            if abs(gap) <= abs(float(lrow["amount"])) * SHORT_PAYMENT_TOLERANCE:
                result.review.append({
                    "entry_id": lrow["entry_id"],
                    "txn_id": bank.loc[bi, "txn_id"],
                    "ledger_amount": float(lrow["amount"]),
                    "bank_amount": bank_amount,
                    "difference": gap,
                    "reason": "Short payment" if gap > 0 else "Over payment",
                })
                open_ledger.discard(li)
                open_bank.discard(bi)
                break

    result.outstanding = ledger.loc[sorted(open_ledger)].reset_index(drop=True)
    result.bank_only = bank.loc[sorted(open_bank)].reset_index(drop=True)
    return result
