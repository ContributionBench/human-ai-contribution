"""Exercise the online adapter entirely offline, including transport failures."""

import io
import json
import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from urllib.error import HTTPError

from contributionbench.hosted import MODELS, OpenAI

LUNA = "gpt-6-luna"
ASTRA = "gpt-6.3-astra"


def completed():
    return {
        "model": LUNA,
        "service_tier": "default",
        "status": "completed",
        "usage": {"input_tokens": 12, "output_tokens": 7},
        "output": [
            {"type": "reasoning", "summary": []},
            {
                "type": "message",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": " MA"},
                    {"type": "output_text", "text": "PLE\n"},
                ],
            },
        ],
    }


class HostedTest(unittest.TestCase):
    def setUp(self):
        # Patch before constructing any provider. Never use a real credential.
        patcher = patch("contributionbench.hosted.build_opener")
        self.build = patcher.start()
        self.addCleanup(patcher.stop)
        self.send = self.build.return_value.open
        self.response = self.send.return_value.__enter__.return_value
        self.response.status = 200
        self.reply(completed())
        env = patch.dict(os.environ, {"OPENAI_API_KEY": "sentinel"})
        env.start()
        self.addCleanup(env.stop)

    def reply(self, obj):
        self.response.read.return_value = json.dumps(obj).encode()

    def test_preview_model_defaults_and_utf8_bytes_need_no_key(self):
        del os.environ["OPENAI_API_KEY"]
        rates = {
            LUNA: (0.1, 0.5, 80, "none"),
            "gpt-6.1-terra": (1, 5, 80, "none"),
            "gpt-6.2-sol": (2, 10, 256, "low"),
            ASTRA: (8, 40, 384, "low"),
        }
        self.assertEqual(set(rates), set(MODELS))
        for model, (incoming, outgoing, cap, effort) in rates.items():
            api = OpenAI(model, budget=1)
            self.assertEqual((api.max_tokens, api.effort), (cap, effort))
            self.assertAlmostEqual(
                api.estimate("猫"), (67 * incoming * 1.25 + cap * outgoing) / 1e6
            )
            api.preflight(1)
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                api("prompt")
            self.assertEqual(api.stats()["requests"], 0)
        self.build.assert_not_called()

    def test_invalid_settings_blocked_locally(self):
        for budget in (True, -1, 0, float("inf"), float("nan"), "5"):
            with self.assertRaises(ValueError):
                OpenAI(LUNA, budget=budget)
        for cap in (True, 15, 128001, 80.5):
            with self.assertRaises(ValueError):
                OpenAI(LUNA, budget=1, max_tokens=cap)
        for model in ("unknown", ASTRA, "gpt-6.2-sol"):
            with self.assertRaises(ValueError):
                OpenAI(model, budget=1, effort="none")
        api = OpenAI(LUNA, budget=1)
        for prompt in (" ", b"prompt", "\ud800", "x" * (272000 - 63)):
            with self.assertRaises(ValueError):
                api(prompt)
        for bad_key in ("", " ", "bad\nheader", "猫"):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                OpenAI(LUNA, budget=1, api_key=bad_key)("prompt")
        self.build.assert_not_called()

    def test_preflight_and_per_call_reject_overspend(self):
        api = OpenAI(LUNA, budget=0.000001)
        for estimate in (api.estimate("a"), -1, float("nan"), float("inf"), True):
            with self.assertRaisesRegex(ValueError, "budget"):
                api.preflight(estimate)
        with self.assertRaisesRegex(ValueError, "budget"):
            api("a")
        self.assertEqual(api.stats()["requests"], 0)
        self.build.assert_not_called()

    def test_request_restricts_destination_and_records_only_usage(self):
        api = OpenAI(LUNA, budget=1, max_tokens=99, effort="low", api_key="override")
        result = api("input 猫")
        self.send.assert_called_once()
        request = self.send.call_args.args[0]
        self.assertGreater(self.send.call_args.kwargs["timeout"], 0)
        self.assertEqual(request.full_url, "https://api.openai.com/v1/responses")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Authorization"), "Bearer override")
        self.assertNotIn("Authorization", request.headers)
        handler = self.build.call_args.args[0]
        self.assertIsNone(
            handler.redirect_request(request, None, 302, "", {}, "https://invalid.test")
        )
        self.assertEqual(
            json.loads(request.data),
            {
                "model": LUNA,
                "input": "input 猫",
                "max_output_tokens": 99,
                "reasoning": {"effort": "low"},
                "store": False,
                "service_tier": "default",
            },
        )
        self.assertEqual(
            result,
            {
                "answer": " MAPLE\n",
                "input_tokens": 12,
                "output_tokens": 7,
                "cost_usd": 0.0000047,
                "status": "completed",
            },
        )
        stats = api.stats()
        self.assertEqual(stats["estimated_usd"], result["cost_usd"])
        self.assertEqual(stats["reserved_usd"], 0)
        self.assertEqual(stats["requests"], 1)
        for sensitive in ("override", "MAPLE", "input 猫"):
            self.assertNotIn(sensitive, repr(stats))

    def test_cache_write_surcharge_without_assuming_discounts(self):
        data = completed()
        data["usage"]["input_tokens_details"] = {
            "cache_write_tokens": 8,
            "cached_tokens": 4,
        }
        self.reply(data)
        api = OpenAI(LUNA, budget=1)
        self.assertEqual(api("input")["cost_usd"], 0.0000049)

    def test_one_reservation_cannot_be_spent_by_two_workers(self):
        entered = threading.Event()
        release = threading.Event()
        manager = self.send.return_value

        def wait_for_second(*args, **kwargs):
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            return manager

        self.send.side_effect = wait_for_second
        budget = OpenAI(LUNA, budget=1).estimate("input")
        api = OpenAI(LUNA, budget=budget)
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(api, "input")
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(api.stats()["reserved_usd"], budget)
                with self.assertRaisesRegex(ValueError, "budget"):
                    api("input")
            finally:
                release.set()
            first.result()
        self.send.assert_called_once()
        self.assertEqual(api.stats()["reserved_usd"], 0)
        with self.assertRaisesRegex(ValueError, "budget"):
            api("input")

    def test_network_errors_keep_reservation_and_redact_details(self):
        secret = "sentinel private-prompt private-reply"
        for exc in (
            TimeoutError(secret),
            HTTPError(
                "https://invalid.test", 429, secret, {}, io.BytesIO(secret.encode())
            ),
        ):
            self.send.reset_mock()
            self.send.side_effect = exc
            api = OpenAI(LUNA, budget=1)
            with self.assertRaises(ValueError) as failure:
                api("private-prompt")
            self.assertIsNone(failure.exception.__context__)
            for word in secret.split():
                self.assertNotIn(word, repr(failure.exception) + repr(api.stats()))
            self.assertEqual(
                api.stats()["reserved_usd"], api.estimate("private-prompt")
            )
            with self.assertRaisesRegex(ValueError, "stopped"):
                api("new input")
            self.send.assert_called_once()

    def test_usage_recorded_even_when_answer_cannot_be_graded(self):
        for issue in ("incomplete", "partial", "refusal", "blank", "missing"):
            data = completed()
            message = data["output"][1]
            if issue == "incomplete":
                data["status"] = "incomplete"
            elif issue == "partial":
                message["status"] = "incomplete"
            elif issue == "refusal":
                message["content"] = [{"type": "refusal", "refusal": "private"}]
            elif issue == "blank":
                message["content"] = [{"type": "output_text", "text": " "}]
            else:
                del message["content"]
            self.reply(data)
            api = OpenAI(LUNA, budget=1)
            with self.assertRaises(ValueError):
                api("input")
            self.assertEqual(api.stats()["failed"], 1)
            self.assertEqual(api.stats()["estimated_usd"], 0.0000047)
            self.assertEqual(api.stats()["reserved_usd"], 0)

    def test_invalid_or_unpriced_responses_never_release_a_reservation(self):
        for patch_values in (
            {"service_tier": "priority"},
            {"model": ASTRA},
            {"usage": {"input_tokens": True, "output_tokens": 5}},
            {"usage": {"input_tokens": 12, "output_tokens": 81}},
            {"usage": {"input_tokens": 12, "output_tokens": -1}},
            {"usage": None},
        ):
            api = OpenAI(LUNA, budget=1)
            self.reply(completed() | patch_values)
            with self.assertRaises(ValueError):
                api("input")
            self.assertEqual(api.stats()["reserved_usd"], api.estimate("input"))
        api = OpenAI(LUNA, budget=1)
        self.response.read.return_value = b"private invalid JSON"
        with self.assertRaisesRegex(ValueError, "invalid data"):
            api("input")
        self.assertEqual(api.stats()["requests"], 1)

    def test_overrun_records_reported_cost_and_stops_further_calls(self):
        data = completed()
        data["usage"]["input_tokens"] = 5000
        self.reply(data)
        api = OpenAI(LUNA, budget=1)
        with self.assertRaisesRegex(ValueError, "exceeded"):
            api("input")
        self.assertEqual(api.stats()["estimated_usd"], 0.0005035)
        with self.assertRaisesRegex(ValueError, "stopped"):
            api("input")
        self.send.assert_called_once()
