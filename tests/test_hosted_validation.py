"""Check usage reconciliation and claim review diagnostics without networking."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from contributionbench.cli import main
from contributionbench.hosted import OpenAI

MODEL = "gpt-6-luna"
COUNTS = {"input_tokens": 12, "output_tokens": 7}


def reply(text, **usage):
    return {
        "model": MODEL,
        "service_tier": "default",
        "status": "completed",
        "usage": {**COUNTS, **usage},
        "output": [
            {
                "type": "message",
                "status": "completed",
                "content": [{"type": "output_text", "text": text}],
            }
        ],
    }


class OpenAIUsageTests(unittest.TestCase):
    def test_invalid_breakdowns_stop_dispatch_and_leave_reserve_intact(self):
        for change in (
            {"input_tokens": 0},
            {"output_tokens": 0},
            {"total_tokens": 20},
            {"total_tokens": 19.0},
            {"total_tokens": None},
            {"input_tokens_details": []},
            {"output_tokens_details": "private"},
            {"input_tokens_details": {"cached_tokens": False}},
            {"input_tokens_details": {"cached_tokens": -1}},
            {"input_tokens_details": {"cached_tokens": 13}},
            {"input_tokens_details": {"cache_write_tokens": True}},
            {"input_tokens_details": {"cached_tokens": 9, "cache_write_tokens": 4}},
            {"output_tokens_details": {"reasoning_tokens": 8}},
            {"output_tokens_details": {"reasoning_tokens": -1}},
            {"output_tokens_details": {"reasoning_tokens": 1.0}},
        ):
            with (
                self.subTest(change=change),
                patch(
                    "contributionbench.hosted._post",
                    return_value=reply("secret", **change),
                ) as send,
            ):
                api = OpenAI(MODEL, budget=1, api_key="stub")
                with self.assertRaises(ValueError) as error:
                    api("local")
                self.assertNotIn("secret", str(error.exception))
                self.assertNotIn("private", str(error.exception))
                with self.assertRaisesRegex(ValueError, "stopped"):
                    api("next")
                send.assert_called_once()
                stats = api.stats()
                self.assertEqual(stats["reserved_usd"], api.estimate("local"))
                self.assertEqual(stats["failed"], 1)
                for field in ("input_tokens", "output_tokens", "estimated_usd"):
                    self.assertEqual(stats[field], 0)

    def test_optional_details_reconcile_without_double_counting(self):
        records = [
            reply("one"),
            reply(
                "two",
                total_tokens=19,
                input_tokens_details={"cached_tokens": 8, "cache_write_tokens": 4},
                output_tokens_details={"reasoning_tokens": 6},
            ),
        ]
        api = OpenAI(MODEL, budget=1, api_key="stub")
        with patch("contributionbench.hosted._post", side_effect=records):
            self.assertEqual(api("first")["cost_usd"], 0.0000047)
            self.assertEqual(api("second")["cost_usd"], 0.0000048)
        stats = api.stats()
        self.assertEqual((stats["input_tokens"], stats["output_tokens"]), (24, 14))
        self.assertEqual(stats["reserved_usd"], 0)


class IdeaReviewTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        source, answer = root / "source.txt", root / "answer.txt"
        source.write_text("Private 雨.\nPrivate sun.", encoding="utf-8")
        answer.write_text("It rains.\nIt shines.", encoding="utf-8")
        self.report = root / "report.json"
        self.args = [
            "ideas",
            "--prompt",
            str(source),
            "--answer",
            str(answer),
            "--model",
            MODEL,
            "--budget",
            "1",
            "--execute",
        ]

    def execute(self, texts, *flags):
        stdout, stderr = io.StringIO(), io.StringIO()
        with (
            patch.object(OpenAI, "_credential", return_value="stub"),
            patch(
                "contributionbench.hosted._post", side_effect=map(reply, texts)
            ) as send,
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            rc = main([*self.args, *flags])
        self.assertEqual(send.call_count, len(texts))
        self.assertNotIn("Private", stderr.getvalue())
        return rc, stdout.getvalue(), stderr.getvalue()

    def test_disjoint_votes_retain_report_but_fail_the_command(self):
        rc, out, log = self.execute(["1 A 1", "2 R 2"], "--json", str(self.report))
        self.assertEqual(rc, 1)
        self.assertIn("0/2 complete review pairs", log)
        self.assertNotIn("Private", out)
        report = json.loads(self.report.read_text(encoding="utf-8"))
        self.assertEqual(report["counts"]["unresolved"], 2)
        self.assertEqual(report["usage"]["failed"], 0)
        self.assertNotIn("valid_pairs", report)

    def test_partial_warning_uses_claim_count_across_batches(self):
        rc, out, log = self.execute(
            ["1 A 1", "1 R 1", "2 A 9", "2 R 2"], "--batch-size", "1", "--json", "-"
        )
        self.assertEqual(rc, 0)
        self.assertIn("1/2 complete review pairs", log)
        self.assertTrue(out.isascii())
        report = json.loads(out)
        self.assertEqual(report["claims"][1]["reason"], "invalid_review")
        self.assertIn("雨", report["sources"][0]["text"])
        self.assertEqual(report["usage"]["requests"], 4)

    def test_valid_unresolved_votes_are_not_format_errors(self):
        for votes, reason in (
            (["1 A 1\n2 D -", "1 S 1\n2 Q -"], "status_disagreement"),
            (["1 A 1\n2 D -", "1 R 2\n2 Q -"], "source_disagreement"),
        ):
            rc, out, log = self.execute(votes, "--json", "-")
            self.assertEqual(rc, 0)
            self.assertNotIn("format warning", log)
            claims = json.loads(out)["claims"]
            self.assertEqual([c["reason"] for c in claims], [reason, "abstention"])
