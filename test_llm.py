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


MODEL_LIST = ["gemini-flash-latest", "gemini-3.5-flash", "gemini-3.5-flash-lite",
              "gemini-3.6-flash-preview", "embedding-001", "gemini-3.5-pro"]


def fake_llm(answer_key, calls, status=200, failing=None):
    """A pretend provider that answers with the correct categories.

    `failing` maps model name -> HTTP status (or "timeout") for models that fail.
    """
    failing = failing or {}

    def post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers, "body": json})
        if status != 200:
            return FakeResponse({}, status)
        outcome = failing.get(json["model"])
        if outcome == "timeout":
            raise requests.Timeout()
        if outcome:
            return FakeResponse({}, outcome)
        prompt = json["messages"][0]["content"]
        ids = re.findall(r'"txn_id": "(B\d+)"', prompt)
        answers = [{"txn_id": i, "category": answer_key.loc[i, "correct_category"],
                    "suggested_entry_id": answer_key.loc[i, "correct_suggested_entry"] or None,
                    "reason": "test"} for i in ids]
        text = "```json\n" + __import__("json").dumps(answers) + "\n```"
        if "anthropic" in url:
            return FakeResponse({"content": [{"text": text}]})
        return FakeResponse({"choices": [{"message": {"content": text}}]})

    def get(url, headers=None, timeout=None):
        calls.append({"url": url, "headers": headers, "body": None})
        return FakeResponse({"data": [{"id": "models/" + m} for m in MODEL_LIST]})

    return post, get


def run(messy, provider, status=200, failing=None, model=None):
    result, key = messy
    calls = []
    original = requests.post, requests.get, llm.RETRY_WAIT_SECONDS
    requests.post, requests.get = fake_llm(key, calls, status, failing)
    llm.RETRY_WAIT_SECONDS = 0
    try:
        config = {**llm.PROVIDERS[provider], "api_key": SECRET_KEY}
        if model:
            config["model"] = model
        rows = llm.categorise(result.bank_only, result.outstanding, use_llm=True, config=config)
    finally:
        requests.post, requests.get, llm.RETRY_WAIT_SECONDS = original
    return rows, [c for c in calls if c["body"] is not None], key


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


@pytest.mark.parametrize("status,hint", [(401, "rejected"), (404, "model name"),
                                         (429, "rate limit"), (503, "overloaded")])
def test_failures_fall_back_to_rules_without_leaking_key(messy, status, hint):
    rows, _, _ = run(messy, "Google Gemini (free tier)", status=status)
    assert all(r["source"] == "Rules" for r in rows)
    assert hint in rows[0]["reason"]
    assert all(SECRET_KEY not in r["reason"] for r in rows)


# ---- model list, retries and automatic switching ----------------------------
def test_models_ranked_best_first():
    ranked = llm.rank_models(MODEL_LIST, llm.PROVIDERS["Google Gemini (free tier)"]["base_url"])
    assert ranked[:3] == ["gemini-3.5-flash-lite", "gemini-flash-latest", "gemini-3.5-flash"]
    assert "embedding-001" not in ranked


@pytest.mark.parametrize("failure", [404, 503, 429, "timeout"])
def test_busy_or_missing_model_switches_automatically(messy, failure):
    rows, calls, _ = run(messy, "Google Gemini (free tier)",
                         failing={"gemini-flash-lite-latest": failure})
    assert all(r["source"] == "LLM" for r in rows)
    assert rows[0]["model"] == "gemini-3.5-flash-lite"


def test_bad_key_does_not_try_other_models(messy):
    _, calls, _ = run(messy, "Google Gemini (free tier)", status=401)
    assert len(calls) == 1


def test_gemini_asks_for_low_reasoning(messy):
    _, calls, _ = run(messy, "Google Gemini (free tier)")
    assert all(c["body"].get("reasoning_effort") == "minimal" for c in calls)
    _, calls, _ = run(messy, "Groq (free tier)")
    assert all("reasoning_effort" not in c["body"] for c in calls)


# ---- Google's invalid-key response and the native model list ----------------
GOOGLE_BAD_KEY = [{"error": {"code": 400, "message": "API key not valid. Please pass a valid API key.",
                             "status": "INVALID_ARGUMENT", "details": [{"reason": "API_KEY_INVALID"}]}}]


def test_google_400_bad_key_is_reported_as_key_problem():
    original = requests.get
    requests.get = lambda *a, **k: FakeResponse(GOOGLE_BAD_KEY, 400)
    try:
        config = {**llm.PROVIDERS["Google Gemini (free tier)"], "api_key": SECRET_KEY}
        with pytest.raises(requests.HTTPError) as caught:
            llm.available_models(config)
    finally:
        requests.get = original
    message = llm.friendly_error(caught.value)
    assert "API key was rejected" in message and SECRET_KEY not in message


def test_gemini_native_model_list_used_as_fallback():
    def get(url, headers=None, params=None, timeout=None):
        if url.endswith("/openai/models"):
            return FakeResponse({"error": {"code": 400, "message": "Not supported"}}, 400)
        assert headers == {"x-goog-api-key": SECRET_KEY} and SECRET_KEY not in url
        return FakeResponse({"models": [
            {"name": "models/gemini-3.5-flash", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/text-embedding-004", "supportedGenerationMethods": ["embedContent"]},
        ]})
    original = requests.get
    requests.get = get
    try:
        config = {**llm.PROVIDERS["Google Gemini (free tier)"], "api_key": SECRET_KEY}
        assert llm.available_models(config) == ["gemini-3.5-flash"]
    finally:
        requests.get = original
