"""Check CLI dispatch, whole-plan budgeting and reporting without network access."""

import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from contributionbench.cli import main
from contributionbench.hosted import OpenAI

MODEL = "gpt-6-luna"
BASE = "Private instruction."
NOTE = "\n\nPrivate first note."
EXTRA = "\n\nPrivate second note with more text 猫."
ANSWER = "Private-expected-answer"


class HostedCliTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.prompt = self.root / "prompt.md"
        self.prompt.write_text(BASE + NOTE + EXTRA, encoding="utf-8")
        self.tests = self.root / "cases.jsonl"
        rows = [
            {
                "id": "c1" if split == "dev" else "c2",
                "split": split,
                "input": "private-" + split,
                "expected": {"route": ANSWER},
            }
            for split in ("dev", "verify")
        ]
        self.tests.write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
        self.trace = self.root / "scores.json"
        self.cut = self.root / "candidate.md"
        self.args = [
            "optimize",
            self.prompt,
            "--tests",
            self.tests,
            "--model",
            MODEL,
            "--json",
            "-",
        ]
        # Exercise the real provider's request format and parser with no network.
        patcher = patch("contributionbench.hosted.build_opener")
        self.build = patcher.start()
        self.addCleanup(patcher.stop)
        self.send = self.build.return_value.open
        self.response = self.send.return_value.__enter__.return_value
        self.response.status = 200
        self.reply = {
            "model": MODEL,
            "service_tier": "default",
            "status": "completed",
            "usage": {"input_tokens": 14, "output_tokens": 5},
            "output": [
                {
                    "type": "message",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": ANSWER}],
                }
            ],
        }
        self.response.read.return_value = json.dumps(self.reply).encode()
        env = patch.dict(os.environ, {"OPENAI_API_KEY": "sentinel"})
        env.start()
        self.addCleanup(env.stop)

    def invoke(self, *args, status=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main([str(arg) for arg in self.args + list(args)])
        self.assertEqual(rc, status, err.getvalue())
        for sensitive in ("sentinel", ANSWER, "private-dev", "private-verify", BASE):
            self.assertNotIn(sensitive, out.getvalue() + err.getvalue())
        return out.getvalue(), err.getvalue()

    def test_keyless_preview_budgets_all_dev_and_most_expensive_verification(self):
        del os.environ["OPENAI_API_KEY"]
        out, _ = self.invoke("--budget", 1, "--repeats", 2, "--max-tokens", 96)
        preview = json.loads(out)
        self.assertEqual(preview["max_requests"], 12)
        self.assertEqual(preview["masks"], 4)
        api = OpenAI(MODEL, budget=1, max_tokens=96)
        dev = sum(
            api.estimate(BASE + suffix + "\nprivate-dev")
            for suffix in ("", NOTE, EXTRA, NOTE + EXTRA)
        )
        verify = sum(
            api.estimate(BASE + suffix + "\nprivate-verify")
            for suffix in (EXTRA, NOTE + EXTRA)
        )
        self.assertAlmostEqual(preview["upper_usd"], 2 * (dev + verify))
        # Even a plan funded through development must cover verification first.
        self.invoke(
            "--execute",
            "--budget",
            2 * dev,
            "--repeats",
            2,
            "--max-tokens",
            96,
            status=2,
        )
        self.build.assert_not_called()

    def test_paid_execution_requires_complete_flag(self):
        with self.assertRaises(SystemExit) as rejected:
            self.invoke("--budget", 1, "--exec")
        self.assertEqual(rejected.exception.code, 2)
        self.build.assert_not_called()

    def test_preview_with_key_does_not_dispatch_or_write_candidate(self):
        self.invoke("--budget", 1, "--trace", self.trace, "--write-prompt", self.cut)
        self.assertFalse(self.trace.exists())
        self.assertFalse(self.cut.exists())
        self.build.assert_not_called()

    def test_invalid_live_settings_and_missing_key_fail_before_dispatch(self):
        for options in (
            (),
            ("--budget", "nan"),
            ("--budget", 1, "--max-tokens", 0),
            ("--budget", 1, "--workers", 0),
            ("--budget", 1, "--effort", "invalid"),
            ("--budget", 1, "--repeats", 65536),
        ):
            self.invoke("--execute", *options, status=2)
        del os.environ["OPENAI_API_KEY"]
        _, err = self.invoke("--execute", "--budget", 1, status=2)
        self.assertIn("OPENAI_API_KEY", err)
        self.build.assert_not_called()

    def test_mock_execution_sends_expected_prompts_and_saves_numeric_scores(self):
        out, _ = self.invoke(
            "--budget",
            1,
            "--execute",
            "--workers",
            2,
            "--repeats",
            2,
            "--max-tokens",
            96,
            "--effort",
            "low",
            "--trace",
            self.trace,
            "--write-prompt",
            self.cut,
        )
        result = json.loads(out)
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["mask"], "00")
        self.assertEqual(self.cut.read_text(encoding="utf-8"), BASE)
        self.assertEqual(result["usage"]["requests"], 12)
        self.assertEqual(result["usage"]["input_tokens"], 12 * 14)
        self.assertEqual(result["usage"]["output_tokens"], 12 * 5)
        self.assertEqual(result["usage"]["reserved_usd"], 0)
        sent = [json.loads(call.args[0].data) for call in self.send.call_args_list]
        self.assertEqual(len(sent), 12)
        self.assertTrue(all(row["reasoning"] == {"effort": "low"} for row in sent))
        self.assertTrue(all(row["max_output_tokens"] == 96 for row in sent))
        self.assertNotIn(ANSWER, repr(sent))
        self.assertCountEqual(
            [row["input"] for row in sent[:8]],
            [
                BASE + suffix + "\nprivate-dev"
                for suffix in ("", NOTE, EXTRA, NOTE + EXTRA)
            ]
            * 2,
        )
        self.assertCountEqual(
            [row["input"] for row in sent[8:]],
            [BASE + suffix + "\nprivate-verify" for suffix in ("", NOTE + EXTRA)] * 2,
        )
        trace = self.trace.read_text(encoding="utf-8")
        self.assertEqual(len(json.loads(trace)["rows"]), 12)
        data = json.loads(trace)
        self.assertEqual(data["schema"], "contributionbench.suite.v2")
        self.assertEqual(data["policy"], {"mask": "00", "min_score": 0, "max_drop": 0})
        self.assertEqual(
            data["settings"], {"provider": "openai", "max_tokens": 96, "effort": "low"}
        )
        self.assertTrue(data["version"])
        for sensitive in ("sentinel", ANSWER, BASE, "private-dev", "private-verify"):
            self.assertNotIn(sensitive, trace)

    def test_transport_failure_does_not_retry_or_publish_partial_run(self):
        self.send.side_effect = TimeoutError("sentinel private-dev")
        out, err = self.invoke(
            "--budget",
            1,
            "--execute",
            "--trace",
            self.trace,
            "--write-prompt",
            self.cut,
            status=2,
        )
        self.send.assert_called_once()
        self.assertIn("reserved_usd", err)
        self.assertEqual(out, "")
        self.assertFalse(self.cut.exists())
        self.assertFalse(self.trace.exists())

    def test_incomplete_response_stops_even_with_parallel_workers(self):
        self.reply["status"] = "incomplete"
        self.response.read.return_value = json.dumps(self.reply).encode()
        _, err = self.invoke(
            "--budget", 1, "--execute", "--workers", 2, "--trace", self.trace, status=2
        )
        self.assertIn("estimated_usd", err)
        self.assertTrue(1 <= self.send.call_count <= 2)
        self.assertFalse(self.trace.exists())
