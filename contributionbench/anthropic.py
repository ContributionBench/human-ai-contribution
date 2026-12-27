"""Single-turn Claude Messages requests and local validation of recorded replies."""

import json
from urllib.request import Request

# Global standard pricing in nanodollars per token for the 32K-input plan.
# https://platform.claude.com/docs/en/about-claude/pricing
RATES = {"claude-haiku-5-5": (100, 500), "claude-sonnet-5-6": (2000, 10000)}


def build(model: str, text: str, max_tokens: int, key: str) -> Request:
    """Prepare one text-only user turn without transport or cache controls."""
    if not isinstance(model, str) or model not in RATES:
        raise ValueError("Unsupported Claude model")
    if type(max_tokens) is not int or not 1 <= max_tokens <= 128_000:
        raise ValueError("Invalid Claude output cap")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a nonempty Claude prompt")
    body = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "service_tier": "standard_only",
        "inference_geo": "global",
    }
    request = Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "anthropic-version": "2026-10-21"},
    )
    request.add_unredirected_header("x-api-key", key)
    return request


def _zero(count):
    return type(count) is int and count == 0


def _unused(counts):
    return counts is None or (
        isinstance(counts, dict) and all(map(_zero, counts.values()))
    )


def parse(model: str, response: dict) -> tuple[str, int, int]:
    """Return visible text and billable totals. Output already includes thinking."""
    if (
        not isinstance(model, str)
        or model not in RATES
        or not isinstance(response, dict)
        or response.get("model") != model
        or response.get("type") != "message"
        or response.get("role") != "assistant"
        or response.get("stop_reason") != "end_turn"
        or response.get("stop_sequence") is not None
        or response.get("error") is not None
        or response.get("status", "completed") != "completed"
        or not isinstance(response.get("content"), list)
    ):
        raise ValueError("Unexpected or incomplete Claude message")

    usage = response.get("usage")
    if (
        not isinstance(usage, dict)
        or usage.get("service_tier") != "standard"
        or usage.get("inference_geo", "global") != "global"
        or usage.get("speed", "standard") != "standard"
        or not _unused(usage.get("server_tool_use"))
        or not _unused(usage.get("cache_creation"))
        or not _zero(usage.get("cache_creation_input_tokens", 0))
        or not _zero(usage.get("cache_read_input_tokens", 0))
    ):
        raise ValueError("Unexpected Claude pricing tier, cache or tool usage")
    incoming, outgoing = usage.get("input_tokens"), usage.get("output_tokens")
    details = usage.get("output_tokens_details")
    if details is None:
        details = {}
    thinking = details.get("thinking_tokens", 0) if isinstance(details, dict) else None
    if (
        type(incoming) is not int
        or not 1 <= incoming <= 32_000
        or type(outgoing) is not int
        or not 1 <= outgoing <= 128_000
        or type(thinking) is not int
        or not 0 <= thinking <= outgoing
    ):
        raise ValueError("Invalid Claude token counts")

    parts = []
    for block in response["content"]:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
        elif not parts and kind in ("thinking", "redacted_thinking"):
            field = "thinking" if kind == "thinking" else "data"
            if not isinstance(block.get(field), str):
                raise ValueError("Malformed Claude thinking block")
        else:
            raise ValueError("Unexpected Claude response block")
    answer = "".join(parts)
    if not answer.strip() or "\0" in answer:
        raise ValueError("Claude returned no usable text")
    try:
        answer.encode()
    except UnicodeError:
        raise ValueError("Invalid Claude response text") from None
    return answer, incoming, outgoing
