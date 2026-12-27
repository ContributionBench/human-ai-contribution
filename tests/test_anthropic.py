"""Exercise the Claude Messages adapter offline using invented replies."""

import json
import unittest

from contributionbench.anthropic import RATES, build, parse

HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-6"


def message():
    return {
        "type": "message",
        "role": "assistant",
        "model": HAIKU,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "content": [{"type": "text", "text": "PINE"}],
        "usage": {"input_tokens": 71, "output_tokens": 44, "service_tier": "standard"},
    }


class ClaudeTests(unittest.TestCase):
    def test_request_and_standard_rates(self):
        self.assertEqual(RATES, {HAIKU: (100, 500), SONNET: (2000, 10000)})
        for model in RATES:
            request = build(model, "Label\n蓝", 512, "fixture-only")
            self.assertEqual(request.full_url, "https://api.anthropic.com/v1/messages")
            self.assertEqual(request.get_method(), "POST")
            self.assertEqual(request.get_header("Anthropic-version"), "2026-10-21")
            self.assertEqual(request.get_header("Content-type"), "application/json")
            self.assertEqual(request.unredirected_hdrs, {"X-api-key": "fixture-only"})
            self.assertNotIn("X-api-key", request.headers)
            self.assertEqual(
                json.loads(request.data),
                {
                    "model": model,
                    "max_tokens": 512,
                    "messages": [{"role": "user", "content": "Label\n蓝"}],
                    "service_tier": "standard_only",
                    "inference_geo": "global",
                },
            )
        for model, prompt, cap in [
            ("unknown", "hello", 100),
            (HAIKU, " ", 100),
            (SONNET, "hi", 128001),
            (SONNET, "hi", 0),
            (HAIKU, "hi", True),
        ]:
            with self.assertRaises(ValueError):
                build(model, prompt, cap, "fixture-only")

    def test_visible_text_and_metered_total(self):
        data = message()
        self.assertEqual(parse(HAIKU, data), ("PINE", 71, 44))
        data["model"] = SONNET
        data["content"] = [
            {"type": "thinking", "thinking": "", "signature": "opaque"},
            {"type": "redacted_thinking", "data": "opaque"},
            {"type": "text", "text": "蓝\n"},
            {"type": "text", "text": "PINE"},
        ]
        data["usage"].update(
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
            cache_creation={"ephemeral_5m_input_tokens": 0},
            output_tokens_details={"thinking_tokens": 38},
            server_tool_use={"web_search_requests": 0},
            inference_geo="global",
            speed="standard",
        )
        self.assertEqual(parse(SONNET, data), ("蓝\nPINE", 71, 44))

    def test_refuses_partial_unexpected_and_nontext_messages(self):
        for key, value in [
            ("type", "error"),
            ("model", SONNET),
            ("role", "user"),
            ("error", {"message": "PRIVATE"}),
            ("status", "incomplete"),
            ("stop_reason", "refusal"),
            ("stop_reason", "max_tokens"),
            ("stop_reason", "tool_use"),
            ("stop_sequence", "end"),
            ("content", None),
            ("content", []),
            ("content", [None]),
            ("content", [{"type": "tool_use"}, {"type": "text", "text": "PRIVATE"}]),
            ("content", [{"type": "thinking", "thinking": "PRIVATE"}]),
            ("content", [{"type": "text", "text": 12}]),
            ("content", [{"type": "text", "text": " \n"}]),
            ("content", [{"type": "text", "text": "PRIVATE\ud800"}]),
            ("usage", None),
            ("usage", {}),
        ]:
            with (
                self.subTest(key=key, value=value),
                self.assertRaises(ValueError) as caught,
            ):
                parse(HAIKU, {**message(), key: value})
            self.assertNotIn("PRIVATE", str(caught.exception))

    def test_rejects_unpriced_or_malformed_usage(self):
        for key, value in [
            ("input_tokens", True),
            ("input_tokens", 32001),
            ("input_tokens", 0),
            ("output_tokens", 1.5),
            ("output_tokens", -1),
            ("output_tokens", 128001),
            ("output_tokens_details", {"thinking_tokens": 45}),
            ("service_tier", "priority"),
            ("service_tier", None),
            ("inference_geo", "us"),
            ("speed", "fast"),
            ("server_tool_use", {"web_search_requests": 1}),
            ("cache_creation", {"ephemeral_1h_input_tokens": 10}),
            ("cache_read_input_tokens", 1),
            ("cache_creation_input_tokens", 1),
            ("cache_read_input_tokens", False),
        ]:
            data = message()
            data["usage"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                parse(HAIKU, data)
