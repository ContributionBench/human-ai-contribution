"""Offline tests for Gemini generateContent request and response conversion."""

import json
import unittest

from contributionbench.gemini import RATES, build, parse

LITE = "gemini-3.5-flash-lite"
FLASH = "gemini-3.6-flash"


def completed():
    return {
        "modelVersion": LITE,
        "usageMetadata": {
            "promptTokenCount": 9,
            "candidatesTokenCount": 2,
            "totalTokenCount": 11,
        },
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "YES"}]},
                "finishReason": "STOP",
            }
        ],
    }


class GeminiTest(unittest.TestCase):
    def test_request_and_conservative_rates(self):
        self.assertEqual(RATES, {LITE: (300, 2500), FLASH: (1500, 7500)})
        for model in RATES:
            req = build(model, "Question 猫", 64, "sentinel")
            self.assertEqual(req.get_method(), "POST")
            self.assertEqual(
                req.full_url,
                "https://generativelanguage.googleapis.com/v1beta/models/"
                + model
                + ":generateContent",
            )
            self.assertNotIn("X-goog-api-key", req.headers)
            self.assertEqual(req.get_header("X-goog-api-key"), "sentinel")
            self.assertEqual(
                json.loads(req.data),
                {
                    "contents": [{"role": "user", "parts": [{"text": "Question 猫"}]}],
                    "generationConfig": {"maxOutputTokens": 64},
                    "serviceTier": "standard",
                    "store": False,
                },
            )
        for model, cap in [(LITE, True), (FLASH, 0), (FLASH, 65537), ("other", 32)]:
            with self.assertRaises(ValueError):
                build(model, "Question", cap, "sentinel")

    def test_visible_text_and_thought_charges(self):
        data = completed()
        self.assertEqual(parse(LITE, data), ("YES", 9, 2))
        data["modelVersion"] = FLASH
        data["usageMetadata"].update(
            thoughtsTokenCount=5, totalTokenCount=16, serviceTier="standard"
        )
        data["candidates"][0]["content"]["parts"] = [
            {"text": "private", "thought": True},
            {"text": "Y", "thoughtSignature": "opaque"},
            {"text": "ES"},
        ]
        self.assertEqual(parse(FLASH, data), ("YES", 9, 7))

    def reject(self, data):
        with self.assertRaises(ValueError) as ctx:
            parse(LITE, data)
        self.assertNotIn("private", str(ctx.exception))

    def test_invalid_usage_tier_or_model(self):
        for change in [
            {"totalTokenCount": 3},
            {"thoughtsTokenCount": True},
            {"thoughtsTokenCount": -1, "totalTokenCount": 10},
            {"promptTokenCount": 0, "totalTokenCount": 2},
            {"candidatesTokenCount": 2.0},
            {"toolUsePromptTokenCount": 1, "totalTokenCount": 12},
            {"serviceTier": "priority"},
            {"cachedContentTokenCount": 10},
            {"toolUsePromptTokensDetails": [{"tokenCount": 4}]},
        ]:
            data = completed()
            data["usageMetadata"].update(change)
            self.reject(data)
        for change in [
            {"modelVersion": FLASH},
            {"error": "private"},
            {"status": "failure"},
            {"usageMetadata": {}},
            {"promptFeedback": {"blockReason": "SAFETY"}},
            {"continuationToken": "private"},
            {"candidates": []},
            {"candidates": completed()["candidates"] * 2},
        ]:
            self.reject(completed() | change)
        self.reject(None)

    def test_incomplete_blocked_or_nontext_content(self):
        for reason in [None, "MAX_TOKENS", "SAFETY", "CONTINUATION", "OTHER"]:
            data = completed()
            data["candidates"][0]["finishReason"] = reason
            self.reject(data)
        data = completed()
        data["candidates"][0]["safetyRatings"] = [{"blocked": True}]
        self.reject(data)
        for part in [
            {"functionCall": {}},
            {"inlineData": {}},
            {"text": "private", "functionCall": {}},
            {"text": "private", "thought": True},
            {"text": "private", "thought": "false"},
            {"text": "  "},
            {"text": "\ud800"},
            {"text": 7},
            None,
        ]:
            data = completed()
            data["candidates"][0]["content"]["parts"] = [part]
            self.reject(data)
