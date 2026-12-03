"""Tests for the LLM layer, with the network replaced by a fake.

Run with:  pytest
"""

from pathlib import Path
import json
import re
import sys

import pandas as pd
import pytest
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import llm  # noqa: E402
from reconcile import reconcile  # noqa: E402

MESSY = ROOT / "sample_data" / "messy"
SECRET_KEY = "sk-test-DO-NOT-LEAK-123"


@pytest.fixture(scope="module")
def messy():
    result = reconcile(pd.read_csv(MESSY / "ledger.csv"), pd.read_csv(MESSY / "bank_statement.csv"))
    key = pd.read_csv(MESSY / "expected_bank_only.csv", dtype=str).fillna("").set_index("txn_id")
    return result, key


class FakeResponse:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)

    def json(self):
        return self.body


def fake_llm(answer_key, calls, status=200):
    """A pretend provider that answers with the correct categories."""
    def post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers, "body": json})
        if status != 200:
            return FakeResponse({}, status)
        prompt = json["messages"][0]["content"]
        ids = re.findall(r'"txn_id": "(B\d+)"', prompt)
        answers = [{"txn_id": i, "category": answer_key.loc[i, "correct_category"],
                    "suggested_entry_id": answer_key.loc[i, "correct_suggested_entry"] or None,
                    "reason": "test"} for i in ids]
        text = "```json\n" + __import__("json").dumps(answers) + "\n```"
        if "anthropic" in url:
            return FakeResponse({"content": [{"text": text}]})
        return FakeResponse({"choices": [{"message": {"content": text}}]})
    return post


def run(messy, provider, status=200):
    result, key = messy
    calls, original = [], requests.post
    requests.post = fake_llm(key, calls, status)
    try:
        config = {**llm.PROVIDERS[provider], "api_key": SECRET_KEY}
        rows = llm.categorise(result.bank_only, result.outstanding, use_llm=True, config=config)
    finally:
        requests.post = original
    return rows, calls, key


@pytest.mark.parametrize("provider", list(llm.PROVIDERS))
def test_every_preset_sends_a_valid_request(messy, provider):
    rows, calls, key = run(messy, provider)
    preset = llm.PROVIDERS[provider]
    assert calls and all(c["url"].startswith(preset["base_url"].rstrip("/")) for c in calls)
    assert all(c["body"]["model"] == preset["model"] for c in calls)
    assert all(r["source"] == "LLM" for r in rows)


def test_key_is_sent_only_in_headers(messy):
    _, calls, _ = run(messy, "Google Gemini (free tier)")
    for c in calls:
        assert SECRET_KEY in json.dumps(c["headers"])
        assert SECRET_KEY not in c["url"] and SECRET_KEY not in json.dumps(c["body"])


def test_large_runs_are_split_into_chunks(messy):
    _, calls, _ = run(messy, "Groq (free tier)")
    expected_calls = -(-len(messy[0].bank_only) // llm.CHUNK_SIZE)
    assert len(calls) == expected_calls


def test_llm_beats_rules_on_messy_data(messy):
    rows, _, key = run(messy, "Anthropic Claude")
    llm_right = sum(r["category"] == key.loc[r["txn_id"], "correct_category"] for r in rows)
    rules_right = sum(llm.rule_based_category(r["description"]) == key.loc[r["txn_id"], "correct_category"]
                      for r in rows)
    assert llm_right == len(rows) and rules_right < llm_right


def test_llm_suggestion_for_unrecognised_payer(messy):
    rows, _, _ = run(messy, "OpenAI")
    ramesh = next(r for r in rows if "RAMESH K" in r["description"])
    assert ramesh["category"] == "Customer receipt" and ramesh["suggested_entry_id"]


@pytest.mark.parametrize("status,hint", [(401, "rejected"), (404, "model name"), (429, "rate limit")])
def test_failures_fall_back_to_rules_without_leaking_key(messy, status, hint):
    rows, _, _ = run(messy, "Google Gemini (free tier)", status=status)
    assert all(r["source"] == "Rules" for r in rows)
    assert hint in rows[0]["reason"]
    assert all(SECRET_KEY not in r["reason"] for r in rows)
