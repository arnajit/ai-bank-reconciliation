# AI Bank Reconciliation Tool

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://arnajit-bank-reconciliation.streamlit.app/)

**Live app: https://arnajit-bank-reconciliation.streamlit.app/**
Open it, tick **Use sample data** and click **Reconcile** to see it work in seconds. No setup needed.

Reconciling a bank statement against invoices is slow, manual work, especially with late payments, split payments, typos in references and unexplained bank charges. This app automates it: upload a bank statement and an invoice ledger, and it matches what it can, flags what needs a human, and explains every rupee of difference between the books and the bank.

## What it does

**Matching (in order of strictness):**

| Step | Rule | Catches |
|---|---|---|
| 0. Duplicates | Identical ledger entries (date, party, reference, amount) | Invoices entered twice |
| 1. Exact | Same amount, same date | Normal payments |
| 2. Date window | Same amount within 5 days | Cheques and late transfers |
| 3. Fuzzy | Same amount within 15 days, and the bank narration resembles the party name or reference (similarity ≥ 0.80) | Typos like `LOGISTCS` or `INV-1O05` |
| 4. Split | 2–4 bank lines for the same party/reference that add up to one invoice | Part payments |
| 5. Short / over paid | One bank line for the same party/reference within 5% of the invoice | Flagged for review, not auto-matched |

**AI step:** bank transactions with no ledger match (charges, interest, refunds) are sent to an LLM, which returns JSON with a category, a likely matching outstanding invoice and a reason. The reply is validated: unknown categories, invented transaction IDs and invented invoice IDs are rejected. Anything the LLM gets wrong, or any LLM failure (no key, timeout, bad JSON), falls back to keyword rules, so the app always produces a result.

**Output:** a summary that breaks the full difference down into outstanding invoices, duplicates, payment differences and bank-only items, plus an Excel report with one sheet per category.

## Sample data

`sample_data/` contains a November 2026 bank statement and ledger with every tricky case built in, plus `expected_results.csv` as the answer key:

| Case | Ledger | Bank | Result |
|---|---|---|---|
| Exact match | L001–L004, L011 | B001–B004, B009 | Matched |
| Late payment | L005, L006 | B005, B006 | Matched (date window) |
| Typos in name or reference | L007, L008 | B010, B011 | Matched (fuzzy) |
| Split payment | L009 (₹50,000) | B007 + B012 | Matched (split) |
| Short payment | L010 (₹7,500) | B008 (₹7,450) | Needs review: ₹50 |
| Duplicate entry | L012 | – | Flagged |
| Unpaid invoice | L013 | – | Outstanding |
| Bank-only items | – | B013–B016 | Categorised by LLM |

The ledger total is ₹90,949.00 and the bank total is ₹81,484.30. The app explains the full ₹9,464.70 gap:

| Item | Amount |
|---|---|
| Unpaid invoice (L013) | +₹15,000.00 |
| Duplicate entry (L012) | −₹3,200.00 |
| Short payment (L010) | +₹50.00 |
| Bank-only items (net) | −₹2,385.30 |
| **Total** | **₹9,464.70** |

## Running it locally

The quickest way to try it is the [live app](https://arnajit-bank-reconciliation.streamlit.app/). To run it on your own machine:

```bash
pip install -r requirements.txt
cp .env.example .env      # optional: add an LLM API key
streamlit run app.py
```

Tick **Use sample data** and click **Reconcile**, or upload your own CSVs:

- **Ledger:** `entry_id, date, party, reference, description, amount`
- **Bank:** `txn_id, date, description, amount`

Positive amounts are money in, negative amounts are money out.

**LLM provider:** set `ANTHROPIC_API_KEY` to use Claude, or `OPENAI_API_KEY` (with optional `OPENAI_BASE_URL`) for any OpenAI-compatible API. Without a key, the app uses keyword rules.

**Docker:**

```bash
docker build -t bank-recon .
docker run -p 7860:7860 --env-file .env bank-recon
```

## Tests

```bash
pytest
```

26 tests cover each matching pass, split and short payments, duplicates, outstanding items, the totals reconciling to the rupee, LLM reply parsing and validation, the keyword fallback, and the Excel export.

## Project structure

```
app.py            Streamlit interface
reconcile.py      Matching engine and summary
llm.py            LLM categorisation, validation and fallback
report.py         Excel report
sample_data/      Sample bank statement, ledger and expected results
tests/            pytest tests
```

## Tech stack

Python, pandas, Streamlit, LLM API (Claude or OpenAI-compatible), openpyxl, pytest, Docker.
