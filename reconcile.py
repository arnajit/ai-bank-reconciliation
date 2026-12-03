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
from functools import lru_cache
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

# Real exports use many different column names. Headers are compared after
# lowercasing and removing everything except letters and digits, so
# "Withdrawal (Dr)" becomes "withdrawaldr".
LEDGER_ALIASES = {
    "entry_id": ["entryid", "voucherno", "vchno", "voucher", "entry", "id"],
    "date": ["date", "voucherdate", "invoicedate", "billdate"],
    "party": ["party", "partyname", "customer", "vendor", "ledgername", "name"],
    "reference": ["reference", "refno", "ref", "invoiceno", "billno"],
    "description": ["description", "narration", "particulars", "remarks"],
    "amount": ["amount", "amt", "value"],
}
BANK_ALIASES = {
    "txn_id": ["txnid", "transactionid", "id"],
    "date": ["date", "txndate", "transactiondate", "trandate", "postingdate", "valuedate"],
    "description": ["description", "narration", "particulars", "details", "remarks",
                    "transactiondetails"],
    "amount": ["amount"],
    "debit": ["debit", "withdrawal", "withdrawaldr", "withdrawalamt", "debitamount", "dr"],
    "credit": ["credit", "deposit", "depositcr", "depositamt", "creditamount", "cr"],
    "balance": ["balance", "closingbalance", "runningbalance"],
}


# ------------------------------------------------------------------ loading
def _key(name) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _rename(df: pd.DataFrame, aliases: dict) -> pd.DataFrame:
    """Rename recognised columns to the standard names."""
    by_key = {_key(c): c for c in df.columns}
    mapping = {}
    for standard, options in aliases.items():
        for option in options:
            if option in by_key and by_key[option] not in mapping:
                mapping[by_key[option]] = standard
                break
    return df.rename(columns=mapping)


def _check_columns(df: pd.DataFrame, required: list, name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {', '.join(missing)}")


def parse_amounts(series: pd.Series) -> pd.Series:
    """Turn '₹1,23,456.00', ' 45000 ', '(250.00)' or blanks into numbers."""
    text = series.fillna("").astype(str).str.strip()
    negative = text.str.startswith("(") & text.str.endswith(")")
    text = text.str.replace(r"[₹,\s()]|Rs\.?|INR", "", regex=True)
    text = text.replace({"": "0", "nan": "0", "None": "0", "-": "0"})
    values = pd.to_numeric(text, errors="raise")
    return values.where(~negative, -values).round(2)


def parse_dates(series: pd.Series) -> pd.Series:
    """ISO dates (2026-11-02) as they are; anything else read day-first (05-07-2026)."""
    text = series.fillna("").astype(str).str.strip()
    if text.str.match(r"^\d{4}-\d{2}-\d{2}").all():
        return pd.to_datetime(text, format="ISO8601")
    return pd.to_datetime(text, dayfirst=True, format="mixed")


def _drop_blank_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(how="all")
    is_blank = df.fillna("").astype(str).apply(lambda col: col.str.strip().isin(["", "nan"])).all(axis=1)
    return df[~is_blank]


def load_ledger(df: pd.DataFrame) -> pd.DataFrame:
    df = _rename(_drop_blank_rows(df.copy()), LEDGER_ALIASES)
    if "description" not in df.columns:
        df["description"] = ""
    _check_columns(df, LEDGER_COLUMNS, "Ledger")
    df["date"] = parse_dates(df["date"])
    df["amount"] = parse_amounts(df["amount"])
    for col in ("entry_id", "party", "reference", "description"):
        df[col] = df[col].fillna("").astype(str).str.strip()
    return df[LEDGER_COLUMNS].reset_index(drop=True)


def load_bank(df: pd.DataFrame) -> pd.DataFrame:
    """Accepts either one signed amount column or separate debit/credit columns."""
    df = _rename(_drop_blank_rows(df.copy()), BANK_ALIASES)
    if "amount" in df.columns:
        df["amount"] = parse_amounts(df["amount"])
    elif "debit" in df.columns and "credit" in df.columns:
        df["amount"] = (parse_amounts(df["credit"]) - parse_amounts(df["debit"])).round(2)
    else:
        raise ValueError("Bank statement needs an amount column, or debit and credit columns")
    if "txn_id" not in df.columns:
        df["txn_id"] = [f"B{i:04d}" for i in range(1, len(df) + 1)]
    _check_columns(df, BANK_COLUMNS, "Bank statement")
    df["date"] = parse_dates(df["date"])
    df["description"] = df["description"].fillna("").astype(str).str.strip()
    df["txn_id"] = df["txn_id"].astype(str).str.strip()
    columns = BANK_COLUMNS + (["balance"] if "balance" in df.columns else [])
    if "balance" in df.columns:
        df["balance"] = parse_amounts(df["balance"])
    return df[columns].reset_index(drop=True)


def check_running_balance(bank: pd.DataFrame) -> dict:
    """If the statement has a balance column, check every row adds up.

    A break means a missing, duplicated or misread transaction, so the
    statement should not be trusted until it is fixed.
    """
    bank = load_bank(bank)
    if "balance" not in bank.columns:
        return {"checked": False, "breaks": []}
    breaks = []
    for i in range(1, len(bank)):
        expected = round(bank.loc[i - 1, "balance"] + bank.loc[i, "amount"], 2)
        if abs(expected - bank.loc[i, "balance"]) > 0.01:
            breaks.append({"txn_id": bank.loc[i, "txn_id"], "expected": expected,
                           "shown": float(bank.loc[i, "balance"])})
    return {"checked": True, "rows": len(bank), "breaks": breaks}


# --------------------------------------------------------------- similarity
def _compact(text: str) -> str:
    """Lowercase and drop everything except letters and digits."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


@lru_cache(maxsize=200_000)
def _best_window_ratio(target: str, text: str) -> float:
    """Best similarity of `target` against any same-length slice of `text`.

    Handles typos ("LOGISTCS") and formatting ("INV1004" vs "INV-1004")
    because both strings are compacted first. Results are cached, and cheap
    upper-bound checks skip slices that cannot beat the best score so far.
    """
    target, text = _compact(target), _compact(text)
    if not target or not text:
        return 0.0
    matcher = SequenceMatcher(None)
    matcher.set_seq2(target)  # SequenceMatcher caches work on the second sequence
    if len(text) <= len(target):
        matcher.set_seq1(text)
        return matcher.ratio()
    best = 0.0
    for size in (len(target), len(target) - 1, len(target) + 1):
        if size <= 0:
            continue
        for start in range(0, len(text) - size + 1):
            matcher.set_seq1(text[start:start + size])
            if matcher.real_quick_ratio() <= best or matcher.quick_ratio() <= best:
                continue
            ratio = matcher.ratio()
            if ratio > best:
                best = ratio
                if best == 1.0:
                    return best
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
    # Plain Python rows are far faster than pandas lookups inside the loops.
    L = ledger.to_dict("records")
    B = bank.to_dict("records")
    for row in L + B:
        row["day"] = row["date"].toordinal()
        row["amount"] = round(float(row["amount"]), 2)

    open_ledger = set(range(len(L)))
    open_bank = set(range(len(B)))

    # Step 0: duplicate ledger entries
    first_seen = {}
    for i, row in enumerate(L):
        key = (row["day"], row["party"].lower(), row["reference"].lower(), row["amount"])
        if key in first_seen:
            result.duplicates.append({
                "entry_id": row["entry_id"],
                "duplicate_of": L[first_seen[key]]["entry_id"],
                "amount": row["amount"],
            })
            open_ledger.discard(i)
        else:
            first_seen[key] = i

    def record(li, bank_ids, match_type, score=None):
        result.matches.append({
            "entry_id": L[li]["entry_id"],
            "txn_ids": [B[b]["txn_id"] for b in bank_ids],
            "match_type": match_type,
            "ledger_amount": L[li]["amount"],
            "bank_amount": round(sum(B[b]["amount"] for b in bank_ids), 2),
            "similarity": None if score is None else round(score, 2),
        })
        open_ledger.discard(li)
        for b in bank_ids:
            open_bank.discard(b)

    # Steps 1-3: one-to-one matches on equal amounts, strictest rule first
    def one_to_one(max_days, need_similarity, match_type):
        by_amount = {}
        for bi in open_bank:
            by_amount.setdefault(B[bi]["amount"], []).append(bi)
        for li in sorted(open_ledger):
            lrow = L[li]
            candidates = []
            for bi in by_amount.get(lrow["amount"], []):
                if bi not in open_bank:
                    continue
                days = abs(B[bi]["day"] - lrow["day"])
                if days > max_days:
                    continue
                score = similarity(lrow, B[bi]["description"]) if need_similarity else 0.0
                if need_similarity and score < SIMILARITY_THRESHOLD:
                    continue
                candidates.append((days, -score, bi, score))
            if candidates:
                _, _, bi, score = min(candidates)
                record(li, [bi], match_type, score if need_similarity else None)

    one_to_one(0, False, "exact")
    one_to_one(DATE_WINDOW_DAYS, False, "date_window")
    one_to_one(FUZZY_WINDOW_DAYS, True, "fuzzy")

    # Steps 4-5: bank lines that clearly belong to a ledger entry by name/reference
    def related_bank_lines(lrow):
        lines = []
        for bi in open_bank:
            brow = B[bi]
            same_sign = (brow["amount"] > 0) == (lrow["amount"] > 0)
            if same_sign and abs(brow["day"] - lrow["day"]) <= SPLIT_WINDOW_DAYS and \
                    similarity(lrow, brow["description"]) >= SIMILARITY_THRESHOLD:
                lines.append(bi)
        return sorted(lines)

    # Step 4: split payments
    for li in sorted(open_ledger):
        lrow = L[li]
        lines = related_bank_lines(lrow)
        found = None
        for size in range(2, min(len(lines), 4) + 1):
            for combo in combinations(lines, size):
                if round(sum(B[b]["amount"] for b in combo), 2) == lrow["amount"]:
                    found = combo
                    break
            if found:
                break
        if found:
            record(li, list(found), "split")

    # Step 5: short or over payments, flagged for a human to review.
    # All candidate pairs are ranked together, so a line quoting an invoice's
    # own reference wins over a line that only shares the party name.
    candidates = []
    for li in sorted(open_ledger):
        lrow = L[li]
        for bi in related_bank_lines(lrow):
            gap = round(lrow["amount"] - B[bi]["amount"], 2)
            if abs(gap) <= abs(lrow["amount"]) * SHORT_PAYMENT_TOLERANCE:
                desc = B[bi]["description"]
                ref_score = _best_window_ratio(lrow["reference"], desc)
                party_score = _best_window_ratio(lrow["party"], desc)
                candidates.append((-ref_score, -party_score, abs(gap), li, bi, gap))
    for _, _, _, li, bi, gap in sorted(candidates):
        if li not in open_ledger or bi not in open_bank:
            continue
        ledger_amount, bank_amount = L[li]["amount"], B[bi]["amount"]
        result.review.append({
            "entry_id": L[li]["entry_id"],
            "txn_id": B[bi]["txn_id"],
            "ledger_amount": ledger_amount,
            "bank_amount": bank_amount,
            "difference": gap,
            "reason": "Short payment" if abs(bank_amount) < abs(ledger_amount)
                      else "Over payment",
        })
        open_ledger.discard(li)
        open_bank.discard(bi)

    result.outstanding = ledger.loc[sorted(open_ledger)].reset_index(drop=True)
    result.bank_only = bank.loc[sorted(open_bank)].reset_index(drop=True)
    return result
