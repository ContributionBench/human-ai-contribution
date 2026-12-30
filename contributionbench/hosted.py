"""Opt-in, single-turn API calls with a shared run budget."""

from __future__ import annotations

import json
import math
import os
import threading
from collections.abc import Iterable
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

_URL = "https://api.openai.com/v1/responses"
# Integer units of $0.000000001 per token. Standard, uncached, short context.
_UNITS = 1_000_000_000
# (input rate, output rate, default output cap, default reasoning effort)
_RATES = {
    "gpt-6-luna": (100, 500, 80, "none"),
    "gpt-6.1-terra": (1000, 5000, 80, "none"),
    "gpt-6.2-sol": (2000, 10000, 256, "low"),
    "gpt-6.3-astra": (8000, 40000, 384, "low"),
}
MODELS = tuple(_RATES)
_MAX_INPUT = 272_000
_MAX_RESPONSE_BYTES = 8_000_000


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _post(body: dict, key: str) -> dict:
    """Send once. Never propagate response bodies, headers or transport errors."""
    request = Request(
        _URL,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    request.add_unredirected_header("Authorization", "Bearer " + key)
    return _send(request, "OpenAI")


def _send(request, provider):
    """Do not forward a credential on redirect or propagate a provider body."""
    try:
        with build_opener(_NoRedirect()).open(request, timeout=90) as response:
            if response.status == 200:
                raw = response.read(_MAX_RESPONSE_BYTES + 1)
                if len(raw) <= _MAX_RESPONSE_BYTES:
                    data = json.loads(raw)
                    if isinstance(data, dict):
                        return data
        message = f"Unexpected {provider} response"
    except HTTPError as exc:
        exc.close()
        message = f"{provider} request failed (HTTP {exc.code})"
    except (HTTPException, OSError, ValueError, RecursionError, EOFError):
        message = f"{provider} request failed or returned invalid data"
    raise ValueError(message)


def _answer(response: dict) -> str:
    if response.get("status") != "completed" or response.get("error") is not None:
        raise ValueError("OpenAI did not complete the response. Check the output cap")
    parts = []
    for item in response["output"]:
        if item["type"] == "reasoning":
            continue
        if item["type"] != "message" or item.get("status") != "completed":
            raise ValueError("Unexpected or incomplete OpenAI message")
        for block in item["content"]:
            if block["type"] != "output_text":
                raise ValueError("OpenAI refused or returned non-text content")
            parts.append(block["text"])
    answer = "".join(parts)
    if not answer.strip():
        raise ValueError("OpenAI returned no answer")
    answer.encode("utf-8")  # Reject lone surrogate escapes in malformed JSON.
    return answer


def _openai_usage(usage):
    """Check the reported breakdown before releasing any reservation."""
    if not isinstance(usage, dict):
        raise ValueError("Invalid OpenAI usage")
    inputs = usage.get("input_tokens_details", {})
    outputs = usage.get("output_tokens_details", {})
    if not isinstance(inputs, dict) or not isinstance(outputs, dict):
        raise ValueError("Invalid OpenAI token details")
    incoming = usage.get("input_tokens")
    outgoing = usage.get("output_tokens")
    cached = inputs.get("cached_tokens", 0)
    writes = inputs.get("cache_write_tokens", 0)
    reasoning = outputs.get("reasoning_tokens", 0)
    if (
        type(incoming) is not int
        or incoming < 1
        or type(outgoing) is not int
        or outgoing < 1
        or type(cached) is not int
        or cached < 0
        or type(writes) is not int
        or not 0 <= writes <= incoming - cached
        or type(reasoning) is not int
        or not 0 <= reasoning <= outgoing
    ):
        raise ValueError("Invalid OpenAI token counts")
    total = usage.get("total_tokens", incoming + outgoing)
    if type(total) is not int or total != incoming + outgoing:
        raise ValueError("Inconsistent OpenAI token total")
    return incoming, outgoing, writes


def _valid_usd(value):
    return type(value) in (int, float) and 0 <= value < math.inf


def estimate_plan(requests: Iterable[tuple[_Metered, str]]) -> float:
    """Add each client's integer reservations before converting to USD."""
    return sum(client._reserve_units(text) for client, text in requests) / _UNITS


class _Metered:
    """Share one ledger across workers, including outstanding reservations."""

    def __init__(self, model, budget, api_key):
        if not _valid_usd(budget) or not budget:
            raise ValueError("budget must be a finite positive USD amount")
        self.model = model
        self.budget = budget
        self._key = api_key
        self._lock = threading.Lock()
        self._requests = self._failed = 0
        self._spent = self._reserved = 0
        self._input = self._output = 0

    def _reserve_units(self, prompt: str) -> int:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a nonempty text prompt")
        try:
            size = len(prompt.encode("utf-8")) + self.framing
        except UnicodeError:
            raise ValueError("Expected a valid UTF-8 prompt") from None
        if size > self.max_input:
            raise ValueError("Prompt estimate exceeds short-context pricing")
        # Reserve for a possible default 30-minute cache write on all input.
        return size * self._in_rate * 5 // 4 + self.max_tokens * self._out_rate

    def estimate(self, prompt: str) -> float:
        """Estimate one request in USD without reading a key or making a request."""
        return self._reserve_units(prompt) / _UNITS

    def preflight(self, estimate_usd: float, *, check_key: bool = False) -> None:
        """Check a whole plan before the first call. Each call also checks its share."""
        if not _valid_usd(estimate_usd) or estimate_usd > self.budget:
            raise ValueError("Invalid estimate or plan exceeds the USD budget")
        if check_key:
            self._credential()

    def _credential(self):
        key = os.environ.get(self.key_name) if self._key is None else self._key
        if not isinstance(key, str) or not key or not all("!" <= c <= "~" for c in key):
            raise ValueError(f"Set {self.key_name} before executing live requests")
        return key

    def __call__(self, prompt: str) -> dict:
        reservation = self._reserve_units(prompt)
        key = self._credential()
        with self._lock:
            if self._failed:
                raise ValueError(
                    f"{self.provider} run stopped after an earlier failure"
                )
            self.preflight((self._spent + self._reserved + reservation) / _UNITS)
            self._reserved += reservation
            self._requests += 1
        try:
            response = self._request(prompt, key)
        except ValueError:
            with self._lock:
                self._failed += 1
            raise
        # Reconcile charges and mark any failure atomically before admitting
        # more work. Previously submitted requests still settle independently.
        with self._lock:
            try:
                return self._settle(response, reservation)
            except (KeyError, TypeError, AttributeError, UnicodeError):
                self._failed += 1
                raise ValueError(f"Malformed {self.provider} response") from None
            except ValueError:
                self._failed += 1
                raise

    def _charge(self, incoming, outgoing, writes, reservation):
        if (
            type(incoming) is not int
            or type(outgoing) is not int
            or type(writes) is not int
            or not 0 < incoming <= self.max_input
            or not 0 <= writes <= incoming
            or not 0 <= outgoing <= self.max_tokens
        ):
            raise ValueError(f"Invalid {self.provider} token counts")
        cost = incoming * self._in_rate + outgoing * self._out_rate
        cost += writes * self._in_rate // 4
        self._reserved -= reservation
        self._spent += cost
        self._input += incoming
        self._output += outgoing
        if cost > reservation:
            raise ValueError(f"{self.provider} usage exceeded the request reservation")
        return {
            "input_tokens": incoming,
            "output_tokens": outgoing,
            "cost_usd": cost / _UNITS,
            "status": "completed",
        }

    def stats(self) -> dict:
        """Return token totals, metered estimates and unresolved reservations."""
        with self._lock:
            return {
                "model": self.model,
                "provider": self.provider,
                "effort": self.effort,
                "max_tokens": self.max_tokens,
                "budget_usd": self.budget,
                "requests": self._requests,
                "failed": self._failed,
                "input_tokens": self._input,
                "output_tokens": self._output,
                "estimated_usd": self._spent / _UNITS,
                "reserved_usd": self._reserved / _UNITS,
            }


class OpenAI(_Metered):
    """OpenAI Responses API for one supported model."""

    provider = "openai"
    key_name = "OPENAI_API_KEY"
    max_input = _MAX_INPUT
    framing = 64

    def __init__(
        self,
        model: str,
        *,
        budget: float,
        max_tokens: int | None = None,
        effort: str | None = None,
        api_key: str | None = None,
    ):
        if model not in MODELS:
            raise ValueError("Unsupported OpenAI model")
        super().__init__(model, budget, api_key)
        self._in_rate, self._out_rate, cap, default = _RATES[model]
        self.max_tokens = cap if max_tokens is None else max_tokens
        self.effort = default if effort is None else effort
        if type(self.max_tokens) is not int or not 16 <= self.max_tokens <= 128_000:
            raise ValueError("max_tokens must be an integer from 16 to 128000")
        if self.effort not in (default, "low", "medium", "high", "xhigh", "max"):
            raise ValueError("Unsupported reasoning effort for this model")

    def _request(self, prompt, key):
        return _post(
            {
                "model": self.model,
                "input": prompt,
                "max_output_tokens": self.max_tokens,
                "reasoning": {"effort": self.effort},
                "store": False,
                "service_tier": "default",
            },
            key,
        )

    def _settle(self, response, reservation):
        if response["model"] != self.model or response["service_tier"] != "default":
            raise ValueError("Unexpected OpenAI model or pricing tier")
        incoming, outgoing, writes = _openai_usage(response.get("usage"))
        usage = self._charge(incoming, outgoing, writes, reservation)
        return {**usage, "answer": _answer(response)}
