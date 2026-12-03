"""Categorise bank-only transactions with an LLM.

Works with either provider, chosen by which key is set in .env:
  ANTHROPIC_API_KEY  -> Claude (Anthropic Messages API)
  OPENAI_API_KEY     -> any OpenAI-compatible chat completions API

The LLM must return JSON. Its answer is validated (known categories, real
transaction and ledger IDs) and any transaction it gets wrong or skips falls
back to simple keyword rules, so the app always produces a result.
"""

import json
import os
import re

import requests

CATEGORIES = [
    "Bank charges",
    "Payment gateway fees",
    "Interest income",
    "Refund",
    "Customer receipt",
    "Supplier payment",
    "Salary",
    "Rent",
    "Tax",
    "Insurance",
    "Utilities",
    "Software & subscriptions",
    "Office expenses",
    "Cash withdrawal",
    "Transfer",
    "Other",
]

# Deliberately simple keyword rules, used when no LLM is available. They only
# look for words, not meaning, so they miss abbreviations like "CHRGS" and get
# fooled by words inside other words ("CURRENT" contains "rent"). The messy
# sample data shows exactly where they fail and why the LLM step exists.
KEYWORD_RULES = [
    (r"charge|fee|gst|sms", "Bank charges"),
    (r"\bint\b|int\.|interest", "Interest income"),
    (r"refund|reversal", "Refund"),
    (r"salary|payroll", "Salary"),
    (r"rent", "Rent"),
    (r"tds|gst pay|tax", "Tax"),
]

TIMEOUT_SECONDS = 60


def rule_based_category(description: str) -> str:
    text = description.lower()
    for pattern, category in KEYWORD_RULES:
        if re.search(pattern, text):
            return category
    return "Other"


def _build_prompt(bank_rows: list, outstanding_rows: list) -> str:
    return f"""You are an accountant reconciling a bank statement.

These bank transactions have no matching ledger entry:
{json.dumps(bank_rows, indent=2)}

These ledger entries are still unmatched (outstanding):
{json.dumps(outstanding_rows, indent=2)}

For EACH bank transaction:
1. Pick one category from: {", ".join(CATEGORIES)}.
2. If one of the outstanding ledger entries is a likely match, give its entry_id, otherwise null.
3. Give a one-sentence reason.

Reply with ONLY a JSON array, no other text:
[{{"txn_id": "...", "category": "...", "suggested_entry_id": null, "reason": "..."}}]"""


def _call_llm(prompt: str) -> str:
    if os.getenv("ANTHROPIC_API_KEY"):
        response = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": os.environ["ANTHROPIC_API_KEY"],
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": os.getenv("LLM_MODEL", "claude-sonnet-5-5"),
                "max_tokens": 1500,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return "".join(b.get("text", "") for b in response.json()["content"])

    if os.getenv("OPENAI_API_KEY"):
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        response = requests.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
            json={
                "model": os.getenv("LLM_MODEL", "gpt-4o-mini"),
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            },
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    raise RuntimeError("No LLM API key set")


def parse_llm_json(text: str) -> list:
    """Pull the JSON array out of the reply, even if wrapped in code fences."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("No JSON array in LLM reply")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, list):
        raise ValueError("LLM reply is not a list")
    return data


def validate(items: list, txn_ids: set, entry_ids: set) -> dict:
    """Keep only well-formed answers about real transactions."""
    valid = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        txn_id = item.get("txn_id")
        category = item.get("category")
        suggestion = item.get("suggested_entry_id")
        if txn_id not in txn_ids or category not in CATEGORIES:
            continue
        if suggestion not in entry_ids:
            suggestion = None
        valid[txn_id] = {
            "category": category,
            "suggested_entry_id": suggestion,
            "reason": str(item.get("reason", ""))[:300],
        }
    return valid


def categorise(bank_only, outstanding, use_llm: bool = True) -> list:
    """Return one categorisation per bank-only transaction."""
    bank_rows = [
        {"txn_id": r.txn_id, "date": str(r.date.date()), "description": r.description,
         "amount": float(r.amount)}
        for r in bank_only.itertuples()
    ]
    outstanding_rows = [
        {"entry_id": r.entry_id, "date": str(r.date.date()), "party": r.party,
         "reference": r.reference, "amount": float(r.amount)}
        for r in outstanding.itertuples()
    ]
    if not bank_rows:
        return []

    llm_answers, error = {}, None
    if use_llm:
        try:
            raw = _call_llm(_build_prompt(bank_rows, outstanding_rows))
            llm_answers = validate(
                parse_llm_json(raw),
                {r["txn_id"] for r in bank_rows},
                {r["entry_id"] for r in outstanding_rows},
            )
        except Exception as exc:  # network, auth, bad JSON: fall back to rules
            error = str(exc)

    results = []
    for row in bank_rows:
        answer = llm_answers.get(row["txn_id"])
        if answer:
            results.append({**row, **answer, "source": "LLM",
                            "needs_review": answer["category"] == "Other"})
        else:
            results.append({
                **row,
                "category": rule_based_category(row["description"]),
                "suggested_entry_id": None,
                "reason": "Keyword rule" + (f" (LLM unavailable: {error})" if error else ""),
                "source": "Rules",
            })
            results[-1]["needs_review"] = results[-1]["category"] == "Other"
    return results
