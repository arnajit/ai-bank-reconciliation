"""Categorise bank-only transactions with an LLM.

The LLM settings come from one of two places:
  1. A config passed in by the app, e.g. a key a visitor pastes in the
     sidebar ("bring your own key"). See PROVIDERS for the presets.
  2. Otherwise, environment variables / .env:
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
CHUNK_SIZE = 25            # transactions per LLM request
MAX_LLM_TRANSACTIONS = 100  # cap per run; the rest use keyword rules

# Presets for the "use your own API key" option. Gemini and Groq offer free
# tiers; model names change over time, so the app lets users edit them.
PROVIDERS = {
    "Google Gemini (free tier)": {
        "kind": "openai_compatible",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-flash-latest",  # Google's alias for the current Flash model
        "key_url": "https://aistudio.google.com/apikey",
        "free": True,
        "steps": ["Open Google AI Studio and sign in with any Google account.",
                  "Click **Create API key** (no credit card needed).",
                  "Copy the key and paste it below."],
    },
    "Groq (free tier)": {
        "kind": "openai_compatible",
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "key_url": "https://console.groq.com/keys",
        "free": True,
        "steps": ["Open the Groq console and sign up (Google or email).",
                  "Click **Create API Key** (no credit card needed).",
                  "Copy the key and paste it below."],
    },
    "OpenRouter": {
        "kind": "openai_compatible",
        "base_url": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
        "key_url": "https://openrouter.ai/keys",
    },
    "Anthropic Claude": {
        "kind": "anthropic",
        "base_url": "https://api.anthropic.com/v1",
        "model": "claude-sonnet-5-5",
        "key_url": "https://console.anthropic.com/settings/keys",
    },
    "OpenAI": {
        "kind": "openai_compatible",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "key_url": "https://platform.openai.com/api-keys",
    },
}


def config_from_env():
    """LLM settings from environment variables, or None if no key is set."""
    if os.getenv("ANTHROPIC_API_KEY"):
        return {"kind": "anthropic", "api_key": os.environ["ANTHROPIC_API_KEY"],
                "base_url": "https://api.anthropic.com/v1",
                "model": os.getenv("LLM_MODEL", "claude-sonnet-5-5")}
    if os.getenv("OPENAI_API_KEY"):
        return {"kind": "openai_compatible", "api_key": os.environ["OPENAI_API_KEY"],
                "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                "model": os.getenv("LLM_MODEL", "gpt-4o-mini")}
    return None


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


def _call_llm(prompt: str, config: dict) -> str:
    """Send one prompt and return the reply text. The key is only sent in a header."""
    base_url = config["base_url"].rstrip("/")
    if config["kind"] == "anthropic":
        response = requests.post(
            f"{base_url}/messages",
            headers={
                "x-api-key": config["api_key"],
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": config["model"],
                "max_tokens": 3000,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return "".join(b.get("text", "") for b in response.json()["content"])

    response = requests.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {config['api_key']}"},
        json={
            "model": config["model"],
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        },
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


# Words that mark models unsuited to a plain text-in, JSON-out request.
_UNSUITABLE = ("embed", "tts", "audio", "image", "vision", "whisper", "guard", "live",
               "transcribe", "moderation", "search", "realtime", "aqa", "learnlm", "gemma")
# Preferred model families per provider, best first.
_PREFERRED = {
    "generativelanguage.googleapis.com": ["flash-latest", "flash", "pro"],
    "api.groq.com": ["llama-3.3-70b", "llama", "gpt-oss", "qwen"],
    "openrouter.ai": [":free"],
    "api.anthropic.com": ["sonnet", "haiku", "opus"],
    "api.openai.com": ["mini", "gpt"],
}


def list_models(config: dict) -> list:
    """Ask the provider which models this key can use."""
    base_url = config["base_url"].rstrip("/")
    if config["kind"] == "anthropic":
        headers = {"x-api-key": config["api_key"], "anthropic-version": "2023-06-01"}
    else:
        headers = {"Authorization": f"Bearer {config['api_key']}"}
    response = requests.get(f"{base_url}/models", headers=headers, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    data = response.json().get("data", [])
    return [str(m.get("id", "")).removeprefix("models/") for m in data if m.get("id")]


def _version(model_id: str) -> tuple:
    return tuple(int(n) for n in re.findall(r"\d+", model_id)[:3])


def pick_model(model_ids: list, base_url: str):
    """Choose the best available text model: preferred family, stable, newest."""
    usable = [m for m in model_ids if not any(w in m.lower() for w in _UNSUITABLE)]
    host = re.sub(r"^https?://", "", base_url).split("/")[0]
    for family in _PREFERRED.get(host, []) + [""]:
        matches = [m for m in usable if family in m.lower()]
        if not matches:
            continue
        stable = [m for m in matches if not any(w in m.lower() for w in
                                                ("preview", "exp", "lite", "nano"))]
        return max(stable or matches, key=lambda m: (_version(m), -len(m)))
    return None


def _friendly_error(exc: Exception) -> str:
    """Short error text that never includes the API key."""
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        code = exc.response.status_code
        hints = {401: "the API key was rejected", 403: "the API key is not allowed to use this model",
                 404: "the model name was not found", 429: "rate limit or free quota reached"}
        return f"HTTP {code}: {hints.get(code, 'request failed')}"
    if isinstance(exc, requests.Timeout):
        return "the request timed out"
    return type(exc).__name__ + ": " + str(exc)[:120]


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


def categorise(bank_only, outstanding, use_llm: bool = True, config: dict = None) -> list:
    """Return one categorisation per bank-only transaction.

    Uses the LLM when use_llm is True and a config (or env key) is available.
    Sends at most MAX_LLM_TRANSACTIONS, CHUNK_SIZE at a time. Anything the LLM
    does not answer validly falls back to keyword rules.
    """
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

    config = config or (config_from_env() if use_llm else None)
    llm_answers, error = {}, None
    if use_llm and config:
        config = dict(config)
        entry_ids = {r["entry_id"] for r in outstanding_rows}
        to_send = bank_rows[:MAX_LLM_TRANSACTIONS]
        retried_model = False
        start = 0
        while start < len(to_send):
            chunk = to_send[start:start + CHUNK_SIZE]
            try:
                raw = _call_llm(_build_prompt(chunk, outstanding_rows), config)
                llm_answers.update(validate(
                    parse_llm_json(raw), {r["txn_id"] for r in chunk}, entry_ids))
                start += CHUNK_SIZE
            except requests.HTTPError as exc:
                # Model renamed or retired: ask the provider what this key can use,
                # switch to the best available model once, and retry the same chunk.
                status = exc.response.status_code if exc.response is not None else None
                if status in (400, 404) and not retried_model:
                    retried_model = True
                    try:
                        replacement = pick_model(list_models(config), config["base_url"])
                    except Exception:
                        replacement = None
                    if replacement and replacement != config["model"]:
                        config["model"] = replacement
                        continue
                error = _friendly_error(exc)
                break
            except Exception as exc:  # network, timeout, bad JSON: fall back to rules
                error = _friendly_error(exc)
                break

    results = []
    for row in bank_rows:
        answer = llm_answers.get(row["txn_id"])
        if answer:
            results.append({**row, **answer, "source": "LLM", "model": config["model"],
                            "needs_review": answer["category"] == "Other"})
        else:
            category = rule_based_category(row["description"])
            results.append({
                **row,
                "category": category,
                "suggested_entry_id": None,
                "reason": "Keyword rule" + (f" (LLM unavailable: {error})" if error else ""),
                "source": "Rules",
                "needs_review": category == "Other",
            })
    return results
