"""Guard one-call provider checks with simulated replies and no real credentials."""

import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from contributionbench.providers import PROVIDERS, client_for
from examples.provider_smoke import PROMPT, main

SECRET = "mock-credential-only"


def completed(provider, model, text):
    if provider == "openai":
        return {
            "model": model,
            "service_tier": "default",
            "status": "completed",
            "usage": {"input_tokens": 40, "output_tokens": 1},
            "output": [
                {
                    "type": "message",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text}],
                }
            ],
        }
    if provider == "anthropic":
        return {
            "type": "message",
            "role": "assistant",
            "model": model,
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": text}],
            "usage": {
                "input_tokens": 40,
                "output_tokens": 1,
                "service_tier": "standard",
            },
        }
    return {
        "modelVersion": model,
        "candidates": [
            {"finishReason": "STOP", "content": {"parts": [{"text": text}]}}
        ],
        "usageMetadata": {
            "promptTokenCount": 40,
            "candidatesTokenCount": 1,
            "totalTokenCount": 41,
        },
    }


class ProviderSmokeTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        network = patch("contributionbench.hosted.build_opener")
        self.open = network.start().return_value.open
        self.addCleanup(network.stop)
        self.reply = self.open.return_value.__enter__.return_value
        self.reply.status = 200
        self.base = [
            "--provider",
            "openai",
            "--model",
            PROVIDERS["openai"][0],
            "--budget",
            "1",
        ]

    def invoke(self, *args, code=0):
        out, log = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(log):
            self.assertEqual(main(list(args)), code, log.getvalue())
        for private in (SECRET, "private-reply"):
            self.assertNotIn(private, out.getvalue() + log.getvalue())
        return (json.loads(out.getvalue()) if out.getvalue() else None), log.getvalue()

    def test_all_models_keyless_preview_and_one_opted_in_request(self):
        for provider, models in PROVIDERS.items():
            for model in models:
                with self.subTest(provider=provider, model=model):
                    self.open.reset_mock()
                    args = ["--provider", provider, "--model", model]
                    client = client_for(provider, model, budget=1)
                    bound = client.estimate(PROMPT)
                    with patch(
                        "contributionbench.hosted._Metered._credential",
                        side_effect=AssertionError,
                    ):
                        plan, log = self.invoke(*args, "--budget", str(bound))
                    self.assertIn(PROMPT, log)
                    self.assertEqual("global inference" in log, provider == "anthropic")
                    self.assertEqual(plan["mode"], "preview")
                    self.assertEqual(plan["upper_usd"], bound)
                    self.assertEqual(plan["max_tokens"], client.max_tokens)
                    self.assertNotIn("passed", plan)
                    self.open.assert_not_called()
                    self.reply.read.return_value = json.dumps(
                        completed(provider, model, " B\n")
                    ).encode()
                    with patch.dict(os.environ, {client.key_name: SECRET}):
                        report, _ = self.invoke(
                            *args, "--budget", str(bound), "--execute"
                        )
                    self.open.assert_called_once()
                    request = self.open.call_args.args[0]
                    self.assertIn(json.dumps(PROMPT).encode(), request.data)
                    self.assertNotIn(SECRET.encode(), request.data)
                    self.assertTrue(report["passed"])
                    self.assertEqual(report["mode"], "execute")
                    self.assertEqual(report["requests"], 1)
                    self.assertEqual(report["upper_usd"], bound)
                    self.assertEqual(report["reserved_usd"], 0)
                    self.assertGreater(report["estimated_usd"], 0)
                    self.assertLessEqual(report["estimated_usd"], bound)

    def test_no_implicit_execution_or_fallback(self):
        os.environ["ANTHROPIC_API_KEY"] = SECRET
        _, error = self.invoke(*self.base, "--execute", code=2)
        self.assertIn("OPENAI_API_KEY", error)
        os.environ["OPENAI_API_KEY"] = SECRET
        self.invoke(*self.base)
        with self.assertRaises(SystemExit) as rejected:
            self.invoke(*self.base, "--exec")
        self.assertEqual(rejected.exception.code, 2)
        for flag, value in (
            ("--model", PROVIDERS["gemini"][0]),
            ("--budget", "nan"),
            ("--budget", "0.000000001"),
            ("--max-tokens", "15"),
            ("--max-tokens", "128001"),
        ):
            self.invoke(*self.base, flag, value, "--execute", code=2)
        self.open.assert_not_called()

    def test_wrong_or_malformed_letter_is_a_failure_without_echo(self):
        os.environ["OPENAI_API_KEY"] = SECRET
        for reply in ("A", "b", "B. private-reply"):
            self.open.reset_mock()
            self.reply.read.return_value = json.dumps(
                completed("openai", PROVIDERS["openai"][0], reply)
            ).encode()
            report, _ = self.invoke(
                *self.base, "--max-tokens", "32", "--execute", code=1
            )
            self.assertIs(report["passed"], False)
            self.assertEqual(report["max_tokens"], 32)
            self.open.assert_called_once()
            self.assertEqual(
                json.loads(self.open.call_args.args[0].data)["max_output_tokens"], 32
            )

    def test_transport_errors_retain_reservation_without_retry_or_echo(self):
        os.environ["OPENAI_API_KEY"] = SECRET
        self.reply.read.side_effect = TimeoutError(SECRET + " private-reply")
        report, _ = self.invoke(*self.base, "--execute", code=2)
        self.open.assert_called_once()
        self.assertIsNone(report["passed"])
        self.assertEqual(report["reserved_usd"], report["upper_usd"])
