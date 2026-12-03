"""Generate the messy sample dataset in sample_data/messy/.

A quarter (Jul-Sep 2026) of a small business: about 150 ledger entries and
about 200 bank lines, exported the way real systems export them:

  Ledger:  "Voucher No, Date, Party Name, Ref No, Narration, Amount"
           day-first dates (05-07-2026), amounts like "1,23,456.00"
  Bank:    "Txn Date, Value Date, Narration, Chq/Ref No, Withdrawal (Dr),
           Deposit (Cr), Balance", blank rows, truncated and misspelt names

Every case the app handles is built in, and two answer keys are written:
  expected_matches.csv    what should happen to every ledger entry
  expected_bank_only.csv  the correct category for every bank-only line,
                          next to what the keyword rules will guess

The data is random but reproducible (fixed seed). Run from the repo root:
    python scripts/generate_messy_sample.py
"""

import csv
import random
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from llm import rule_based_category  # noqa: E402
from reconcile import similarity  # noqa: E402

OUT = ROOT / "sample_data" / "messy"
rng = random.Random(42)

START, END = date(2026, 7, 1), date(2026, 9, 30)
OPENING_BALANCE = 1_200_000.00

CUSTOMERS = [
    "Sharma Traders", "Patel Electronics", "Rao & Sons", "Mehta Enterprises",
    "Singh Logistics", "Bose Retail", "Ghosh Agencies", "Iyer Consulting",
    "Kapoor Textiles", "Reddy Pharma", "Nair Exports", "Banerjee & Co",
    "Joshi Hardware", "Desai Foods", "Chatterjee Prints", "Malhotra Motors",
    "Agarwal Steels", "Pillai Spices", "Saxena Furnishings", "Verma Plastics",
    "Kulkarni Labs", "Mukherjee Books", "Shah & Sons", "Bhatia Garments",
    "Menon Systems", "Trivedi Chemicals", "Dutta Ceramics", "Chopra Jewellers",
    "Pandey Packaging", "Sinha Automotive", "Bajaj Wholesale", "Kohli Sports",
    "Thakur Dairy", "Ramesh Kumar & Co",
]
SUPPLIERS = [
    "Kumar Supplies", "Das Stationers", "Lakshmi Paper Mills", "Universal Couriers",
    "Apex Office Solutions", "Metro Freight", "Sunrise Packaging", "Prime Electricals",
    "Galaxy IT Services", "Om Sai Transport", "Vinayak Traders", "Bharat Cartons",
]
IFSC = ["SBIN0001234", "HDFC0000456", "ICIC0007788", "UTIB0003344", "KKBK0000912"]
UPI_BANKS = ["OKAXIS", "OKHDFC", "YBL", "OKSBI", "PAYTM"]

used_amounts = set()
FIXED_AMOUNTS = {59, 295, 2000, 4212, 6500, 12480, 50000, 85000, 100000}
used_amounts.update(float(a) for a in FIXED_AMOUNTS)


def unique_amount(low, high, paise_chance=0.35):
    while True:
        value = rng.randint(low, high)
        if rng.random() < paise_chance:
            value += rng.randint(1, 99) / 100
        value = round(float(value), 2)
        if value not in used_amounts:
            used_amounts.add(value)
            return value


def random_date(start=START, end=END):
    return start + timedelta(days=rng.randint(0, (end - start).days))


def digits(n):
    return "".join(rng.choice("0123456789") for _ in range(n))


def short(name, size=20):
    return name.upper().replace("&", "AND")[:size].strip()


def typo(name):
    """Misspell one word: drop an inner vowel or swap two letters."""
    words = name.split()
    i = max(range(len(words)), key=lambda k: len(words[k]))
    w = words[i]
    vowels = [k for k in range(1, len(w) - 1) if w[k].lower() in "aeiou"]
    if vowels and rng.random() < 0.6:
        k = rng.choice(vowels)
        w = w[:k] + w[k + 1:]
    else:
        k = rng.randint(1, len(w) - 3)
        w = w[:k] + w[k + 1] + w[k] + w[k + 2:]
    words[i] = w
    return " ".join(words)


def ref_variant(ref):
    """INV-2031 -> INV2031 or INV-2O31 (letter O for zero)."""
    if "0" in ref and rng.random() < 0.5:
        k = ref.index("0")
        return ref[:k] + "O" + ref[k + 1:]
    return ref.replace("-", "")


def receipt_narration(party, ref):
    p = short(party)
    return rng.choice([
        f"NEFT CR-{rng.choice(IFSC)}-{p}-{ref}-N{digits(9)}",
        f"UPI/CR/{digits(12)}/{short(party, 14)}/{rng.choice(UPI_BANKS)}/{ref}",
        f"IMPS/P2A/{digits(12)}/{p}/{ref}",
        f"CHQ DEP {digits(6)} {p}",
        f"BY CLG-{digits(6)}-{p}",
    ])


def payment_narration(party, ref):
    p = short(party)
    return rng.choice([
        f"NEFT DR-{rng.choice(IFSC)}-{p}-{ref}",
        f"RTGS DR-{p}-{ref}-{digits(8)}",
        f"CHQ {digits(6)} CLEARED {p}",
        f"UPI/DR/{digits(12)}/{short(party, 14)}/{ref}",
    ])


ledger, bank, expected = [], [], []
inv_no, bill_no = 2001, 801


def add_ledger(d, party, ref, narration, amount):
    entry_id = f"JV-{len(ledger) + 1:04d}"
    ledger.append({"entry_id": entry_id, "date": d, "party": party,
                   "reference": ref, "description": narration, "amount": amount})
    return entry_id


def add_bank(d, narration, amount, tag):
    bank.append({"date": d, "description": narration, "amount": amount, "tag": tag})
    return tag


# ---- monthly fixed items: always exact matches -----------------------------
for month in (7, 8, 9):
    d = date(2026, month, 1)
    rent = 85000.0
    used_amounts.add(rent)
    eid = add_ledger(d, "Gupta Properties", f"RENT-{d:%b}".upper(), "Office rent", -rent)
    tag = add_bank(d, f"IMPS/P2A/{digits(12)}/GUPTA PROPERTIES/RENT {d:%b}".upper(), -rent, eid)
    expected.append((eid, [tag], "matched", "exact"))

    d = date(2026, month, 28)
    salary = -unique_amount(410000, 440000, 0)
    eid = add_ledger(d, "Staff Payroll", f"SAL-{d:%b}".upper(), "Salaries", salary)
    add_bank(d, f"NEFT DR BULK SAL {d:%b}26".upper(), salary, eid)
    expected.append((eid, [eid], "matched", "exact"))

# ---- invoices and bills with every kind of case ----------------------------
CASES = (["exact"] * 50 + ["date_window"] * 17 + ["fuzzy"] * 9 + ["split"] * 6
         + ["short"] * 5 + ["over"] * 1 + ["outstanding"] * 7)

for n in range(250):
    is_receipt = n < 195
    party = rng.choice(CUSTOMERS[:-1] if is_receipt else SUPPLIERS)
    if is_receipt:
        ref, inv_no = f"INV-{inv_no}", inv_no + 1
        amount = unique_amount(2000, 150000)
        narration = "Sales receipt"
    else:
        ref, bill_no = f"BILL-{bill_no}", bill_no + 1
        amount = -unique_amount(1500, 90000)
        narration = rng.choice(["Purchase payment", "Courier charges paid", "Freight paid"])

    case = rng.choice(CASES)
    if case == "over" and not is_receipt:
        case = "short"
    d = random_date(START, END - timedelta(days=32))
    if case == "outstanding":
        d = random_date(END - timedelta(days=20), END)
    eid = add_ledger(d, party, ref, narration, amount)
    nar = receipt_narration if is_receipt else payment_narration

    if case == "exact":
        add_bank(d, nar(party, ref), amount, eid)
        expected.append((eid, [eid], "matched", "exact"))
    elif case == "date_window":
        add_bank(d + timedelta(days=rng.randint(1, 5)), nar(party, ref), amount, eid)
        expected.append((eid, [eid], "matched", "date_window"))
    elif case == "fuzzy":
        row = {"party": party, "reference": ref}
        while True:
            text = (f"NEFT CR-{short(typo(party))}-{ref_variant(ref)}" if is_receipt
                    else f"NEFT DR-{short(typo(party))}-{ref_variant(ref)}")
            if similarity(row, text) >= 0.85:
                break
        add_bank(d + timedelta(days=rng.randint(7, 14)), text, amount, eid)
        expected.append((eid, [eid], "matched", "fuzzy"))
    elif case == "split":
        parts = rng.choice([2, 2, 3])
        while True:
            cuts = sorted(rng.sample(range(1, 10), parts - 1))
            shares = [b - a for a, b in zip([0] + cuts, cuts + [10])]
            pieces = [round(amount * s / 10, 2) for s in shares[:-1]]
            pieces.append(round(amount - sum(pieces), 2))
            if not any(p in used_amounts for p in pieces) and len(set(pieces)) == parts:
                break
        used_amounts.update(pieces)
        tags = []
        for k, piece in enumerate(pieces):
            label = "PART PMT" if k < len(pieces) - 1 else "BAL PMT"
            day = d + timedelta(days=rng.randint(1, 6) + 9 * k)
            tag = f"{eid}#{k}"
            add_bank(day, f"NEFT {'CR' if is_receipt else 'DR'}-{short(party)}-{label} {ref}",
                     piece, tag)
            tags.append(tag)
        assert round(sum(pieces), 2) == amount
        expected.append((eid, tags, "matched", "split"))
    elif case in ("short", "over"):
        while True:
            if case == "short":  # customer or we paid a little less (e.g. TDS deducted)
                gap = round(abs(amount) * rng.choice([0.01, 0.02]), 2)
                paid = round(amount - gap if amount > 0 else amount + gap, 2)
                text = f"NEFT {'CR' if is_receipt else 'DR'}-{short(party)}-{ref} LESS TDS"
            else:  # customer paid a little more
                paid = round(amount + rng.uniform(10, 200), 2)
                text = f"NEFT CR-{short(party)}-{ref}"
            if paid not in used_amounts:
                break
        used_amounts.add(paid)
        add_bank(d + timedelta(days=rng.randint(0, 6)), text, paid, eid)
        expected.append((eid, [eid], "review", "amount_difference"))
    else:
        expected.append((eid, [], "unmatched_ledger", "outstanding"))

# ---- duplicate ledger entries (entered twice) ------------------------------
for original in rng.sample([e for e in expected if e[3] == "exact" and e[0].startswith("JV")
                            and not ledger[int(e[0][3:]) - 1]["party"] in
                            ("Gupta Properties", "Staff Payroll")], 4):
    row = dict(ledger[int(original[0][3:]) - 1])
    row["entry_id"] = f"JV-{len(ledger) + 1:04d}"
    ledger.append(row)
    expected.append((row["entry_id"], [], "flagged", "duplicate"))

# ---- a payment from an unrecognisable sender, for the LLM to suggest -------
d = date(2026, 9, 2)
amount = unique_amount(20000, 60000, 0)
ramesh = add_ledger(d, "Ramesh Kumar & Co", f"INV-{inv_no}", "Sales receipt", amount)
expected.append((ramesh, [], "unmatched_ledger", "outstanding"))
add_bank(d + timedelta(days=21), f"UPI/CR/{digits(12)}/RAMESH K/OKAXIS", amount,
         "BANKONLY:Customer receipt:" + ramesh)

# ---- bank-only lines with messy narrations ---------------------------------
BANK_ONLY = [  # (narration, low, high, sign, correct category, months)
    ("CHRGS FOR NEFT/RTGS {mon}", 17, 60, -1, "Bank charges", (7, 8, 9)),
    ("MAINT CHGS {mon}26", 295, 295, -1, "Bank charges", (7, 8, 9)),
    ("SMS ALERT CHARGES QTR", 59, 59, -1, "Bank charges", (9,)),
    ("ACH DR RAZORPAY SOFTWARE PVT LTD", 900, 4200, -1, "Payment gateway fees", (7, 8, 9)),
    ("NACH DR HDFC ERGO GEN INS {d6}", 12480, 12480, -1, "Insurance", (7,)),
    ("BIL/ONL/{d6}/AIRTEL/POSTPAID", 1800, 2600, -1, "Utilities", (7, 8, 9)),
    ("BIL/ONL/{d6}/BSES RAJDHANI POWER", 14000, 22000, -1, "Utilities", (7, 8, 9)),
    ("ACH DR GOOGLE WORKSPACE IN", 4212, 4212, -1, "Software & subscriptions", (7, 8, 9)),
    ("POS 4521XXXXXXXX9012 AMAZON PAY IN", 1500, 9000, -1, "Office expenses", (7, 8, 9)),
    ("NEFT DR-PRINTWELL INT'L-ADV", 6500, 6500, -1, "Office expenses", (8,)),
    ("ATW/S1AN{d6}/MG ROAD BLR", 10000, 20000, -1, "Cash withdrawal", (7, 9)),
    ("GST PMT CPIN {d14}", 30000, 60000, -1, "Tax", (7, 8, 9)),
    ("CBDT TAX PMT CHALLAN 281 {d6}", 6000, 9000, -1, "Tax", (7, 8, 9)),
    ("TRF TO CURRENT A/C XX7781", 100000, 100000, -1, "Transfer", (8,)),
    ("TRF FRM XX4521 SELF", 50000, 50000, 1, "Transfer", (9,)),
    ("IMPS P2A REV {d12}", 500, 3000, 1, "Refund", (8, 9)),
    ("REFUND TO CUSTOMER SHAH AND SONS", 2000, 2000, -1, "Refund", (9,)),
    ("INT CR SB 01-07-26 TO 30-09-26", 1100, 1900, 1, "Interest income", (9,)),
]
for text, low, high, sign, category, months in BANK_ONLY:
    for month in months:
        day = date(2026, month, rng.randint(3, 27)) if "INT CR" not in text \
            else date(2026, 9, 30)
        narration = text.format(mon=date(2026, month, 1).strftime("%b").upper(),
                                d6=digits(6), d12=digits(12), d14=digits(14))
        value = float(low) if low == high else unique_amount(low, high, 0.3)
        add_bank(day, narration, sign * value, f"BANKONLY:{category}:")

# ---- write the bank statement: sorted, ids, running balance, blanks --------
bank.sort(key=lambda b: (b["date"], b["description"]))
balance = OPENING_BALANCE
tag_to_txn = {}
for i, b in enumerate(bank, 1):
    b["txn_id"] = f"B{i:04d}"
    balance = round(balance + b["amount"], 2)
    b["balance"] = balance
    tag_to_txn.setdefault(b["tag"], []).append(b["txn_id"])

OUT.mkdir(parents=True, exist_ok=True)


def money(x):
    return f"{x:,.2f}"


with open(OUT / "bank_statement.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["Txn Date", "Value Date", "Narration", "Chq/Ref No",
                "Withdrawal (Dr)", "Deposit (Cr)", "Balance"])
    for i, b in enumerate(bank):
        if i in (60, 140):
            w.writerow([""] * 7)  # empty rows, as in many bank exports
        w.writerow([b["date"].strftime("%d/%m/%Y"), b["date"].strftime("%d/%m/%Y"),
                    b["description"], digits(10) if rng.random() < 0.4 else "",
                    money(-b["amount"]) if b["amount"] < 0 else "",
                    money(b["amount"]) if b["amount"] > 0 else "",
                    money(b["balance"])])

ledger.sort(key=lambda r: (r["date"], r["entry_id"]))
with open(OUT / "ledger.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["Voucher No", "Date", "Party Name", "Ref No", "Narration", "Amount"])
    for r in ledger:
        w.writerow([r["entry_id"], r["date"].strftime("%d-%m-%Y"), r["party"] + rng.choice(["", " "]),
                    r["reference"], r["description"], money(r["amount"])])


with open(OUT / "expected_matches.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["ledger_id", "bank_txn_ids", "status", "match_type"])
    for entry_id, tags, status, match_type in sorted(expected):
        txns = []
        for t in tags:
            txns += tag_to_txn[t]
        w.writerow([entry_id, ";".join(sorted(txns)), status, match_type])

with open(OUT / "expected_bank_only.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["txn_id", "description", "amount", "correct_category",
                "correct_suggested_entry", "keyword_rules_category"])
    for b in bank:
        if b["tag"].startswith("BANKONLY:"):
            _, category, suggestion = b["tag"].split(":", 2)
            w.writerow([b["txn_id"], b["description"], f"{b['amount']:.2f}", category,
                        suggestion, rule_based_category(b["description"])])

print(f"Ledger entries: {len(ledger)}  Bank lines: {len(bank)}  "
      f"Closing balance: {balance:,.2f}")
