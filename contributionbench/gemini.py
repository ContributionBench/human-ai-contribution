"""Single-turn text requests for the Gemini Developer API. No transport."""

import json
from urllib.request import Request

# Standard text nanodollars per token, including thoughts in the output.
# Use the higher published 2027-01-01 Flash price even during the promotion.
# https://aistudio.google.com/docs/pricing
RATES = {
    "gemini-3.5-flash-lite": (300, 2500),
    "gemini-3.6-flash": (1500, 7500),
}
_BASE = "https://generativelanguage.googleapis.com/v1beta/models/"


def build(model: str, text: str, max_tokens: int, key: str) -> Request:
    if not isinstance(model, str) or model not in RATES:
        raise ValueError("Unsupported Gemini model")
    if type(max_tokens) is not int or not 1 <= max_tokens <= 65_536:
        raise ValueError("Invalid Gemini output token limit")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a nonempty Gemini prompt")
    body = {
        "contents": [{"role": "user", "parts": [{"text": text}]}],
        "generationConfig": {"maxOutputTokens": max_tokens},
        "serviceTier": "standard",
        "store": False,
    }
    request = Request(
        _BASE + model + ":generateContent",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    request.add_unredirected_header("x-goog-api-key", key)
    return request


def _usage(usage):
    incoming = usage["promptTokenCount"]
    visible = usage["candidatesTokenCount"]
    thoughts = usage.get("thoughtsTokenCount", 0)
    cached = usage.get("cachedContentTokenCount", 0)
    tools = usage.get("toolUsePromptTokenCount", 0)
    total = usage["totalTokenCount"]
    if (
        any(
            type(n) is not int
            for n in (incoming, visible, thoughts, cached, tools, total)
        )
        or not 1 <= incoming <= 32_000
        or not 0 <= cached <= incoming
        or visible < 1
        or thoughts < 0
        or visible + thoughts > 65_536
        or tools != 0
        or usage.get("toolUsePromptTokensDetails")
        or total != incoming + visible + thoughts
        or usage.get("serviceTier", "standard") not in ("standard", "unspecified")
    ):
        raise ValueError("Unexpected Gemini usage or pricing tier")
    return incoming, visible + thoughts


def _answer(candidates):
    if not isinstance(candidates, list) or len(candidates) != 1:
        raise ValueError("Expected one Gemini candidate")
    candidate = candidates[0]
    if candidate.get("finishReason") != "STOP" or any(
        r.get("blocked", False) is not False for r in candidate.get("safetyRatings", [])
    ):
        raise ValueError("Gemini response blocked or incomplete. Check the output cap")
    if candidate.get("groundingMetadata") or candidate.get("urlContextMetadata"):
        raise ValueError("Unexpected Gemini tool use")
    content = candidate["content"]
    parts = content["parts"]
    if content.get("role", "model") != "model" or not isinstance(parts, list):
        raise ValueError("Unexpected Gemini content")
    answer = []
    for part in parts:
        if (
            not isinstance(part, dict)
            or part.keys() - {"text", "thought", "thoughtSignature", "partMetadata"}
            or not isinstance(part.get("text"), str)
            or type(part.get("thought", False)) is not bool
        ):
            raise ValueError("Expected Gemini text without tool calls")
        if not part.get("thought"):
            answer.append(part["text"])
    text = "".join(answer)
    if not text.strip():
        raise ValueError("Gemini returned no answer")
    text.encode("utf-8")
    return text


def parse(model: str, response: dict) -> tuple[str, int, int]:
    """Return visible answer, total input and billable output including thoughts."""
    try:
        if (
            not isinstance(model, str)
            or model not in RATES
            or response.get("modelVersion") != model
            or response.get("error") is not None
            or "status" in response
            or "continuationToken" in response
            or response.get("promptFeedback", {}).get("blockReason") is not None
        ):
            raise ValueError("Unexpected or blocked Gemini response")
        incoming, outgoing = _usage(response["usageMetadata"])
        return _answer(response["candidates"]), incoming, outgoing
    except (KeyError, TypeError, AttributeError, UnicodeError):
        raise ValueError("Malformed Gemini response") from None
