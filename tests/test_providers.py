"""Full CLI integrations over a fake transport with disjoint provider credentials."""

import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from contributionbench.cli import main
from contributionbench.providers import PROVIDERS, client_for


def completed(provider, model):
    if provider == "anthropic":
        return {
            "type": "message",
            "role": "assistant",
            "model": model,
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "PASS"}],
            "usage": {
                "input_tokens": 13,
                "output_tokens": 6,
                "service_tier": "standard",
            },
        }
    return {
        "modelVersion": model,
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {"role": "model", "parts": [{"text": "PASS"}]},
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 13,
            "candidatesTokenCount": 2,
            "thoughtsTokenCount": 4,
            "totalTokenCount": 19,
        },
    }


class MultiProviderTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.prompt = self.root / "prompt.md"
        self.prompt.write_text("Return a single label.\n\nConsider the tone.")
        self.cases = self.root / "cases.json"
        self.cases.write_text(
            json.dumps(
                [
                    {
                        "id": s,
                        "input": s + " private",
                        "expected": {"label": "PASS"},
                        "split": s,
                    }
                    for s in ("dev", "verify")
                ]
            )
        )
        self.base = [
            "optimize",
            str(self.prompt),
            "--tests",
            str(self.cases),
            "--json",
            "-",
        ]
        env = patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "openai-test",
                "ANTHROPIC_API_KEY": "claude-test",
                "GEMINI_API_KEY": "gemini-test",
            },
            clear=True,
        )
        env.start()
        self.addCleanup(env.stop)
        patcher = patch("contributionbench.hosted.build_opener")
        self.open = patcher.start().return_value.open
        self.addCleanup(patcher.stop)
        self.reply = self.open.return_value.__enter__.return_value
        self.reply.status = 200

    def invoke(self, *flags, code=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(main(self.base + list(flags)), code, err.getvalue())
        for private in ("openai-test", "gemini-test", "claude-test", "PASS", "private"):
            self.assertNotIn(private, out.getvalue() + err.getvalue())
        return json.loads(out.getvalue()) if out.getvalue() else {}

    def test_credentials_do_not_fall_back_or_follow_another_model(self):
        for provider, other in [("anthropic", "gemini"), ("gemini", "anthropic")]:
            m = PROVIDERS[provider][0]
            os.environ.pop(provider.upper() + "_API_KEY")
            args = ["--model", m, "--budget", "1"]
            self.invoke(*args, "--execute", code=2)
            self.invoke(*args, "--provider", other, "--execute", code=2)
            self.assertEqual(
                self.invoke(*args, "--provider", provider)["max_requests"], 4
            )
            self.invoke(*args, "--provider", provider, "--execute", code=2)
            self.invoke(*args, "--provider", provider, "--effort", "high", code=2)
        self.open.assert_not_called()

    def test_every_new_model_previews_executes_and_replays(self):
        for provider in ("gemini", "anthropic"):
            for model in PROVIDERS[provider]:
                self.open.reset_mock()
                with self.subTest(model=model):
                    self.reply.read.return_value = json.dumps(
                        completed(provider, model)
                    ).encode()
                    args = [
                        "--provider",
                        provider,
                        "--model",
                        model,
                        "--max-tokens",
                        "128",
                    ]
                    preview = self.invoke(*args, "--budget", "1")
                    self.assertEqual(preview["provider"], provider)
                    self.assertGreater(preview["upper_usd"], 0)
                    self.invoke(*args, "--execute", "--budget", "0.0000001", code=2)
                    self.open.assert_not_called()
                    path = self.root / (model + ".ndjson")
                    report = self.invoke(
                        *args,
                        "--budget",
                        "1",
                        "--execute",
                        "--trace",
                        str(path),
                        "--require-cut",
                    )
                    self.assertEqual(report["usage"]["provider"], provider)
                    self.assertEqual(report["usage"]["input_tokens"], 52)
                    self.assertEqual(report["usage"]["output_tokens"], 24)
                    self.assertLess(
                        report["usage"]["estimated_usd"], preview["upper_usd"]
                    )
                    self.assertEqual(report["usage"]["reserved_usd"], 0)
                    self.assertEqual(report["status"], "verified")
                    headers = {"anthropic": "X-api-key", "gemini": "X-goog-api-key"}
                    for call in self.open.call_args_list:
                        req = call.args[0]
                        self.assertEqual(
                            req.get_header(headers[provider]),
                            os.environ[provider.upper() + "_API_KEY"],
                        )
                        self.assertIsNone(req.get_header("Authorization"))
                        self.assertNotIn(b"PASS", req.data)
                        self.assertNotIn(b"-test", req.data)
                    self.assertEqual(len(path.read_text().splitlines()), 1)
                    self.assertNotIn("private", path.read_text())
                    self.assertNotIn("-test", path.read_text())
                    replay = self.invoke("--observations", str(path), "--require-cut")
                    self.assertEqual(replay["verify"], report["verify"])
                    self.assertEqual(replay["settings"]["provider"], provider)
                    self.assertEqual(self.open.call_count, 4)
                    self.invoke(
                        "--observations", str(path), "--provider", provider, code=2
                    )
                    bad = json.loads(path.read_text())
                    bad["settings"]["provider"] = "openai"
                    path.write_text(json.dumps(bad))
                    self.invoke("--observations", str(path), code=2)

    def test_unknown_or_incomplete_responses_keep_reservation(self):
        for provider in ("gemini", "anthropic"):
            api = client_for(provider, PROVIDERS[provider][0], budget=1)
            self.reply.read.return_value = b'{"error":"private message"}'
            with self.assertRaises(ValueError) as err:
                api("private text")
            self.assertNotIn("private", str(err.exception))
            self.assertEqual(api.stats()["reserved_usd"], api.estimate("private text"))
            self.assertEqual(api.stats()["failed"], 1)
            with self.assertRaisesRegex(ValueError, "stopped"):
                api("next")

    def test_new_providers_restrict_cap_and_input(self):
        for provider in ("gemini", "anthropic"):
            model = PROVIDERS[provider][0]
            for cap in (True, 15, 65537):
                with self.assertRaises(ValueError):
                    client_for(provider, model, budget=1, max_tokens=cap)
            client = client_for(provider, model, budget=1)
            self.assertEqual(client.max_tokens, 1024)
            with self.assertRaises(ValueError):
                client.estimate("x" * 32000)
        self.open.assert_not_called()
