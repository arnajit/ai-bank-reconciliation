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
import time
from concurrent.futures import ThreadPoolExecutor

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

TIMEOUT_SECONDS = 40        # per request; a slower model is swapped for another
TIME_BUDGET_SECONDS = 120   # for the whole LLM step, including retries
CHUNK_SIZE = 20             # transactions per LLM request
PARALLEL_REQUESTS = 3       # chunks sent at the same time after the first succeeds
MAX_LLM_TRANSACTIONS = 100  # cap per run; the rest use keyword rules
MAX_MODELS_TO_TRY = 4       # when a model is busy, missing or too slow
RETRY_WAIT_SECONDS = 2
RETRYABLE = {429, 500, 502, 503, 504}  # busy, rate-limited or temporary errors

# Presets for the "use your own API key" option. Gemini and Groq offer free
# tiers; model names change over time, so the app lets users edit them.
PROVIDERS = {
    "Google Gemini (free tier)": {
        "kind": "openai_compatible",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-flash-lite-latest",  # Google's alias for the current fast model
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
3. Give a short reason (at most 12 words).

Reply with ONLY a JSON array, no other text:
[{{"txn_id": "...", "category": "...", "suggested_entry_id": null, "reason": "..."}}]"""


def _host(base_url: str) -> str:
    return re.sub(r"^https?://", "", base_url).split("/")[0]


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

    body = {
        "model": config["model"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
    }
    # Gemini models "think" before answering by default, which is slow and can
    # time out. This is a simple classification task, so ask for minimal thinking.
    if _host(base_url) == "generativelanguage.googleapis.com" and config.get("low_reasoning", True):
        body["reasoning_effort"] = "minimal"
    response = requests.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {config['api_key']}"},
        json=body,
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


# ------------------------------------------------------------- model choice
# Words that mark models unsuited to a plain text-in, JSON-out request.
_UNSUITABLE = ("embed", "tts", "audio", "image", "vision", "whisper", "guard", "live",
               "transcribe", "moderation", "search", "realtime", "aqa", "learnlm", "gemma",
               "robotics", "computer-use", "veo", "imagen", "lyria", "native")
# Preferred model families per provider, best first (regular expressions).
_PREFERRED = {
    # Flash-Lite first: it is the fastest, has the most free quota, and is
    # plenty for categorising bank lines. Then Flash, then Pro (slow).
    "generativelanguage.googleapis.com": [r"flash-lite-latest$", r"flash-lite", r"flash-latest$",
                                          r"flash", r"pro"],
    "api.groq.com": [r"llama-3\.3-70b", r"gpt-oss-120b", r"llama-4", r"gpt-oss", r"qwen",
                     r"llama"],
    "openrouter.ai": [r":free$"],
    "api.anthropic.com": [r"sonnet", r"haiku", r"opus"],
    "api.openai.com": [r"gpt-.*mini", r"gpt-"],
}


def list_models(config: dict) -> list:
    """Ask the provider which models this key can use."""
    base_url = config["base_url"].rstrip("/")
    if config["kind"] == "anthropic":
        headers = {"x-api-key": config["api_key"], "anthropic-version": "2023-06-01"}
    else:
        headers = {"Authorization": f"Bearer {config['api_key']}"}
    try:
        response = requests.get(f"{base_url}/models", headers=headers, timeout=20)
        response.raise_for_status()
        data = response.json().get("data", [])
        models = [str(m.get("id", "")).removeprefix("models/") for m in data if m.get("id")]
        if models:
            return models
    except requests.HTTPError as exc:
        if _host(base_url) != "generativelanguage.googleapis.com" or is_key_error(exc):
            raise
    if _host(base_url) == "generativelanguage.googleapis.com":
        return _list_gemini_native(config)
    return []


def _list_gemini_native(config: dict) -> list:
    """Gemini's own model list (the key goes in a header, never in the URL)."""
    response = requests.get(
        "https://generativelanguage.googleapis.com/v1beta/models",
        headers={"x-goog-api-key": config["api_key"]},
        params={"pageSize": 1000},
        timeout=20,
    )
    response.raise_for_status()
    return [m["name"].removeprefix("models/") for m in response.json().get("models", [])
            if "generateContent" in m.get("supportedGenerationMethods", [])]


def _version(model_id: str) -> tuple:
    return tuple(int(n) for n in re.findall(r"\d+", model_id)[:3])


def rank_models(model_ids: list, base_url: str) -> list:
    """Usable text models, best first: preferred family, stable before preview, newest."""
    families = _PREFERRED.get(_host(base_url), [])
    ranked = []
    for m in dict.fromkeys(model_ids):
        low = m.lower()
        if any(w in low for w in _UNSUITABLE):
            continue
        family = next((i for i, pattern in enumerate(families) if re.search(pattern, low)),
                      len(families))
        unstable = any(w in low for w in ("preview", "exp", "nano"))
        ranked.append(((family, unstable, tuple(-n for n in _version(m)), len(m)), m))
    return [m for _, m in sorted(ranked)]


def available_models(config: dict) -> list:
    """Models this key can use, best first. Raises on a bad key or network error."""
    return rank_models(list_models(config), config["base_url"])


def pick_model(model_ids: list, base_url: str):
    ranked = rank_models(model_ids, base_url)
    return ranked[0] if ranked else None


_KEY_PATTERNS = r"(AIza[\w-]{10,}|sk-[\w-]{10,}|gsk_[\w-]{10,}|AQ\.[\w.-]{10,}|[A-Za-z0-9_-]{32,})"


def _provider_message(response) -> str:
    """The error text the provider sent back, with anything key-like removed."""
    try:
        body = response.json()
        if isinstance(body, list) and body:
            body = body[0]
        error = body.get("error", body) if isinstance(body, dict) else {}
        message = error.get("message", "") if isinstance(error, dict) else str(error)
        details = json.dumps(error.get("details", "")) if isinstance(error, dict) else ""
    except Exception:
        message, details = getattr(response, "text", "")[:300], ""
    text = f"{message} {details}"
    return re.sub(_KEY_PATTERNS, "[hidden]", text).strip()


def is_key_error(exc: Exception) -> bool:
    """True when the provider rejected the API key itself.

    Google returns 400 (not 401) for an invalid key, so the message is checked too.
    """
    if not isinstance(exc, requests.HTTPError) or exc.response is None:
        return False
    if exc.response.status_code in (401, 403):
        return True
    text = _provider_message(exc.response).lower()
    return any(w in text for w in ("api_key_invalid", "api key not valid", "invalid api key",
                                   "incorrect api key", "api key expired", "permission_denied"))


def friendly_error(exc: Exception) -> str:
    """Short error text that never includes the API key."""
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        code = exc.response.status_code
        if is_key_error(exc):
            return (f"HTTP {code}: the API key was rejected. Check that you copied the whole "
                    "key, with no spaces, and that it is a key for this provider.")
        hints = {400: "the request was rejected", 404: "the model name was not found",
                 429: "rate limit or free quota reached", 500: "the provider had an internal error",
                 503: "the model is overloaded right now", 504: "the provider timed out"}
        detail = _provider_message(exc.response)
        detail = f" ({detail[:160]})" if detail else ""
        return f"HTTP {code}: {hints.get(code, 'request failed')}{detail}"
    if isinstance(exc, requests.Timeout):
        return "the request timed out"
    if isinstance(exc, requests.ConnectionError):
        return "could not connect to the provider"
    return type(exc).__name__ + ": " + str(exc)[:120]


_friendly_error = friendly_error  # older name


class _Session:
    """Sends prompts for one run, retrying and switching models when needed.

    - Busy, rate-limited or slow (429, 5xx, timeout): wait and retry once,
      then switch to the next-best model.
    - Model missing or unsupported (400, 404): switch model straight away.
    - Bad key (401, 403): stop; switching would not help.
    Models are tried in the provider's own ranked list, at most
    MAX_MODELS_TO_TRY, within TIME_BUDGET_SECONDS for the whole run.
    """

    def __init__(self, config: dict):
        self.config = dict(config)
        self.tried = [self.config["model"]]
        self.candidates = None
        self.deadline = time.monotonic() + TIME_BUDGET_SECONDS
        self.switches = []

    def _next_model(self) -> bool:
        if len(self.tried) >= MAX_MODELS_TO_TRY:
            return False
        if self.candidates is None:
            try:
                self.candidates = available_models(self.config)
            except Exception:
                self.candidates = []
        for model in self.candidates:
            if model not in self.tried:
                self.switches.append((self.config["model"], model))
                self.config["model"] = model
                self.tried.append(model)
                return True
        return False

    def send(self, prompt: str) -> str:
        retried = False
        while True:
            if time.monotonic() > self.deadline:
                raise TimeoutError("the AI step took too long")
            try:
                return _call_llm(prompt, self.config)
            except (requests.HTTPError, requests.Timeout) as exc:
                status = (exc.response.status_code
                          if isinstance(exc, requests.HTTPError) and exc.response is not None
                          else "timeout")
                if status in (401, 403) or is_key_error(exc):
                    raise
                if status == 400 and self.config.get("low_reasoning", True) and \
                        _host(self.config["base_url"]) == "generativelanguage.googleapis.com":
                    self.config["low_reasoning"] = False  # model may not accept the setting
                    continue
                if status in RETRYABLE and not retried:
                    retried = True
                    time.sleep(RETRY_WAIT_SECONDS)
                    continue
                if status in RETRYABLE or status in (400, 404, "timeout"):
                    if self._next_model():
                        retried = False
                        self.config["low_reasoning"] = True
                        continue
                raise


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
    Sends at most MAX_LLM_TRANSACTIONS, CHUNK_SIZE at a time, retrying and
    switching models when the provider is busy. Anything the LLM does not
    answer validly falls back to keyword rules.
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
        entry_ids = {r["entry_id"] for r in outstanding_rows}
        to_send = bank_rows[:MAX_LLM_TRANSACTIONS]
        chunks = [to_send[i:i + CHUNK_SIZE] for i in range(0, len(to_send), CHUNK_SIZE)]

        def run_chunk(session, chunk):
            raw = session.send(_build_prompt(chunk, outstanding_rows))
            answers = validate(parse_llm_json(raw), {r["txn_id"] for r in chunk}, entry_ids)
            for answer in answers.values():
                answer["model"] = session.config["model"]
            return answers

        # The first request finds a model that works (switching if needed) ...
        session = _Session(config)
        try:
            llm_answers.update(run_chunk(session, chunks[0]))
        except Exception as exc:  # anything left over: fall back to rules
            error = friendly_error(exc)
        # ... then the remaining chunks go out at the same time with that model.
        if error is None and len(chunks) > 1:
            settled = dict(session.config)
            with ThreadPoolExecutor(max_workers=PARALLEL_REQUESTS) as pool:
                futures = [pool.submit(run_chunk, _Session(settled), c) for c in chunks[1:]]
                for future in futures:
                    try:
                        llm_answers.update(future.result())
                    except Exception as exc:
                        error = friendly_error(exc)

    results = []
    for row in bank_rows:
        answer = llm_answers.get(row["txn_id"])
        if answer:
            results.append({**row, **answer, "source": "LLM",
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
