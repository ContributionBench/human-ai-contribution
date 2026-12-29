"""Distinguish unparseable review rows, valid zero coverage and failed requests."""

import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from contributionbench.cli import main
from contributionbench.idea_lab import ideas_html
from contributionbench.uptake import trace_uptake

ITEMS = [
    {"id": "a", "text": "It rains.", "weight": 2},
    {"id": "b", "text": "It is cold."},
]
DRAFT = "It rains."


def response(text):
    return {
        "model": "gpt-6-luna",
        "service_tier": "default",
        "status": "completed",
        "usage": {"input_tokens": 20, "output_tokens": 8},
        "output": [
            {
                "type": "message",
                "status": "completed",
                "content": [{"type": "output_text", "text": text}],
            }
        ],
    }


class ChecklistReportingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def execute(self, replies, *args):
        ideas, draft = self.root / "ideas.json", self.root / "draft.txt"
        ideas.write_text(json.dumps(ITEMS), encoding="utf-8")
        draft.write_text(DRAFT, encoding="utf-8")
        cmd = [
            "uptake",
            "--ideas",
            str(ideas),
            "--draft",
            str(draft),
            "--model",
            "gpt-6-luna",
            "--budget",
            "1",
            "--execute",
            *args,
        ]
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "sentinel"}, clear=True),
            patch("contributionbench.hosted._post", side_effect=replies) as send,
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = main(cmd)
        self.assertEqual(send.call_count, 2)
        self.assertNotIn("sentinel", out.getvalue() + err.getvalue())
        return code, out.getvalue(), err.getvalue()

    def test_no_matching_pair_is_unavailable_even_if_each_reviewer_voted(self):
        votes = [response("1 A 1"), response("2 P -")]
        code, out, err = self.execute(votes, "--json", "-")
        self.assertEqual(code, 1)
        report = json.loads(out)
        self.assertEqual(report["review_status"], "no_valid_pairs")
        self.assertEqual(report["valid_pairs"], 0)
        self.assertEqual(report["invalid_pairs"], 2)
        self.assertEqual(report["usage"]["failed"], 0)
        self.assertIsNone(report["supported_share"])
        self.assertEqual(report["sensitivity"], [0, 1])
        self.assertEqual(report["weighted_shares"]["uncertain"], 1)
        self.assertIn("0/2 complete review pairs", err)
        path = self.root / "diagnostic.json"
        code, out, _ = self.execute(votes, "--json", str(path))
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), report)
        self.assertIn("No complete review pairs", out)
        self.assertNotIn("%", out)

    def test_partial_keeps_all_weights_and_separates_provider_failures(self):
        code, out, err = self.execute(
            [response("1 A 1\n2 C 1"), response("1 R 1\n2 P -")], "--json", "-"
        )
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["review_status"], "partial")
        self.assertEqual(report["valid_pairs"], 1)
        self.assertEqual(report["invalid_pairs"], 1)
        self.assertEqual(report["sensitivity"], [2 / 3, 1])
        self.assertEqual(report["ideas"][1]["reason"], "invalid_review")
        self.assertIn("1/2 complete review pairs", err)
        self.assertIn("Provider failures: 0", err)

    def test_true_zero_and_valid_abstentions_or_disagreements(self):
        code, out, err = self.execute(
            [response("1 B 1\n2 C -"), response("1 S 1\n2 P -")]
        )
        self.assertEqual(code, 0)
        self.assertIn("Weighted checklist kept 0.0%", out)
        self.assertNotIn("format warning", err)
        judge = Mock(side_effect=["1 D -", "1 Q -", "2 C -", "2 R 1"])
        report = trace_uptake(ITEMS, DRAFT, judge, batch_size=1)
        self.assertEqual(report["review_status"], "complete")
        self.assertEqual(report["valid_pairs"], 2)
        self.assertEqual(report["invalid_pairs"], 0)
        self.assertEqual(report["counts"]["uncertain"], 2)
        self.assertEqual(report["supported_share"], 0)
        self.assertEqual(report["sensitivity"], [0, 1])

    def test_transport_failure_is_an_error_without_a_partial_report(self):
        path = self.root / "failed.json"
        code, out, err = self.execute(
            [response("1 C -"), ValueError("Request timed out")], "--json", str(path)
        )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("Provider failures: 1", err)
        self.assertNotIn("format warning", err)
        self.assertFalse(path.exists())

    def test_prompt_lab_uses_fresh_files_as_well(self):
        with (
            patch("tempfile.tempdir", str(self.root)),
            patch("webbrowser.open") as launch,
            redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(main(["lab"]), 0)
            self.assertEqual(main(["lab"]), 0)
        self.assertEqual(len(list(self.root.glob("contributionbench-lab-*.html"))), 2)
        self.assertEqual(launch.call_count, 2)
        self.assertNotEqual(launch.call_args_list[0], launch.call_args_list[1])

    def test_implicit_launch_repeats_and_explicit_html_stays_exclusive(self):
        old = self.root / "contributionbench-ideas.html"
        old.write_text("untouched", encoding="utf-8")
        saved = self.root / "saved.html"
        with (
            patch("tempfile.tempdir", str(self.root)),
            patch("webbrowser.open") as launch,
            redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(main(["idea-lab"]), 0)
            self.assertEqual(main(["idea-lab"]), 0)
            self.assertEqual(main(["idea-lab", "--html", str(saved)]), 0)
            self.assertEqual(main(["idea-lab", "--html", str(old)]), 2)
            self.assertEqual(main(["idea-lab", "--html", str(saved)]), 2)
        self.assertEqual(old.read_text(encoding="utf-8"), "untouched")
        pages = list(self.root.glob("contributionbench-ideas-*.html"))
        self.assertEqual(len(pages), 2)
        self.assertEqual(launch.call_count, 2)
        self.assertCountEqual(
            [c.args[0] for c in launch.call_args_list],
            [page.resolve().as_uri() for page in pages],
        )
        for page in [*pages, saved]:
            self.assertEqual(page.read_text(encoding="utf-8"), ideas_html())
