"""Offline CLI checks for claim reviews, uptake, decision replay and contrast."""

import io
import json
import math
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from contributionbench.cli import main
from contributionbench.counterfactual import plan_decision
from contributionbench.hosted import OpenAI
from contributionbench.ideas import plan_ideas
from contributionbench.providers import PROVIDERS
from contributionbench.uptake import plan_uptake

PRIMARY, REVIEWER = "gpt-6-luna", "gpt-6.3-astra"
KEY = "private-key-for-mock-only"
SOURCE = "The secret island is called 雨.\r\nIts ferry leaves at noon."
ANSWER = "The island is named 雨.\r\nThe ferry departs at midnight."
IDEAS = [
    {"id": "island", "text": "The island is named 雨.", "weight": 3},
    {"id": "boat", "text": "The ferry departs at midnight."},
]


def response(text, model=PRIMARY):
    """Supply the real metering and response parser with a fabricated reply."""
    body = {
        "model": model,
        "service_tier": "default",
        "status": "completed",
        "usage": {"input_tokens": 30, "output_tokens": 9},
        "output": [
            {
                "type": "message",
                "status": "completed",
                "content": [{"type": "output_text", "text": text}],
            }
        ],
    }
    return json.dumps(body).encode()


class IdeaCliTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, {"OPENAI_API_KEY": KEY}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        network = patch("contributionbench.hosted.build_opener")
        self.open = network.start().return_value.open
        self.addCleanup(network.stop)
        self.reply = self.open.return_value.__enter__.return_value
        self.reply.status = 200
        self.source = self.root / "source.txt"
        self.source.write_bytes(SOURCE.encode("utf-8-sig"))
        self.answer = self.root / "answer.txt"
        self.answer.write_bytes(ANSWER.encode())
        checklist = self.save("checklist.json", IDEAS)
        self.case = json.loads(
            (
                Path(__file__).resolve().parents[1] / "examples/ideas/decision.json"
            ).read_text(encoding="utf-8")
        )
        self.casepath = self.save("decision.json", self.case)
        self.review = [
            (
                ["ideas", "--prompt", self.source, "--answer", self.answer],
                plan_ideas(SOURCE, ANSWER, batch_size=1),
            ),
            (
                ["uptake", "--ideas", checklist, "--draft", self.source],
                plan_uptake(IDEAS, SOURCE, batch_size=1),
            ),
        ]
        self.decision = ["counterfactual", self.casepath]
        self.hosted = ["--model", PRIMARY, "--budget", 1]
        self.losses = self.save(
            "losses.json",
            [
                {
                    "id": "destination",
                    "weight": 2,
                    "pairs": [{"reference": [4, 5], "prompt": [3, 2]}],
                }
            ],
        )

    def save(self, name, value):
        path = self.root / name
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def load_private(self, path):
        if os.name == "posix":
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        text = path.read_text(encoding="utf-8")
        self.assertNotIn(KEY, text)
        return json.loads(text)

    def invoke(self, *args, status=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(map(str, args)))
        self.assertEqual(code, status, err.getvalue())
        output, log = out.getvalue(), err.getvalue()
        self.assertNotIn(KEY, output + log)
        for text in ("secret island", "island is named", "Alder", "midnight"):
            self.assertNotIn(text, log)
            if out.getvalue().strip()[:1] != "{":
                self.assertNotIn(text, output)
        return output, log

    def test_previews_budget_both_models_before_any_dispatch(self):
        del os.environ["OPENAI_API_KEY"]
        primary = OpenAI(PRIMARY, budget=1, max_tokens=128)
        reviewer = OpenAI(REVIEWER, budget=1, max_tokens=128)
        for args, requests in self.review:
            with self.subTest(command=args[0]):
                options = [
                    *args,
                    "--batch-size",
                    1,
                    "--model",
                    PRIMARY,
                    "--reviewer-model",
                    REVIEWER,
                    "--max-tokens",
                    128,
                ]
                preview = self.root / (args[0] + ".preview.json")
                out, _ = self.invoke(*options, "--budget", 1, "--json", preview)
                self.assertEqual(out, "")
                report = self.load_private(preview)
                self.assertEqual(report["mode"], "preview")
                self.assertEqual(report["requests"], 4)
                self.assertEqual(report["reviewer_model"], REVIEWER)
                self.assertNotIn("secret island", repr(report))
                totals = [
                    math.fsum(client.estimate(r) for r in requests[i::2])
                    for i, client in enumerate((primary, reviewer))
                ]
                self.assertAlmostEqual(report["upper_usd"], sum(totals))
                # Each ledger fits by itself. Together the two would overspend.
                with patch.dict(os.environ, {"OPENAI_API_KEY": KEY}):
                    _, err = self.invoke(
                        *options, "--budget", max(totals), "--execute", status=2
                    )
                self.assertIn("budget", err)
        self.open.assert_not_called()

    def test_separate_reviewers_exact_requests_and_private_output(self):
        for args, requests in self.review:
            with self.subTest(command=args[0]):
                self.open.reset_mock()
                self.reply.read.side_effect = [
                    response("1 A 1"),
                    response("1 R 1", REVIEWER),
                    response("2 B 2"),
                    response("2 S 2", REVIEWER),
                ]
                path = self.root / (args[0] + ".json")
                out, _ = self.invoke(
                    *args,
                    *self.hosted,
                    "--batch-size",
                    1,
                    "--reviewer-model",
                    REVIEWER,
                    "--max-tokens",
                    128,
                    "--execute",
                    "--json",
                    path,
                )
                report = self.load_private(path)
                self.assertEqual(report["requests"], 4)
                self.assertEqual(report["usage"]["requests"], 4)
                self.assertEqual(report["usage"]["reserved_usd"], 0)
                ledgers = report["usage"]["by_model"]
                self.assertEqual([row["requests"] for row in ledgers], [2, 2])
                self.assertEqual(
                    report["usage"]["estimated_usd"],
                    sum(row["estimated_usd"] for row in ledgers),
                )
                self.assertEqual(self.open.call_count, 4)
                for i, call in enumerate(self.open.call_args_list):
                    request = call.args[0]
                    self.assertEqual(
                        request.get_header("Authorization"), "Bearer " + KEY
                    )
                    self.assertNotIn(KEY.encode(), request.data)
                    body = json.loads(request.data)
                    self.assertFalse(body["store"])
                    self.assertEqual(body["model"], (PRIMARY, REVIEWER)[i % 2])
                    self.assertEqual(body["input"], requests[i])
                if args[0] == "ideas":
                    self.assertIn("contradicted", out)
                    self.assertEqual(report["counts"]["supported"], 1)
                    self.assertEqual(
                        "".join(s["text"] for s in report["sources"]), SOURCE
                    )
                    self.assertEqual(
                        "".join(s["text"] for s in report["claims"]), ANSWER
                    )
                else:
                    self.assertIn("75.0%", out)
                    self.assertEqual(report["supported_share"], 0.75)
                    self.assertEqual(report["ideas"][1]["passages"], [2])

    def test_default_reviewer_uses_one_ledger_and_stdout_is_clean_json(self):
        args, _ = self.review[0]
        self.reply.read.side_effect = [
            response("1 A 1\n2 B 2"),
            response("1 R 1\n2 P -"),
        ]
        output, _ = self.invoke(*args, *self.hosted, "--execute", "--json", "-")
        result = json.loads(output)
        self.assertEqual(result["counts"]["unresolved"], 1)
        self.assertEqual(len(result["usage"]["by_model"]), 1)
        self.assertEqual(result["usage"]["requests"], 2)

    def test_incomplete_paid_flags_missing_keys_and_bad_reviewers_do_not_send(self):
        for args in [*(a for a, _ in self.review), self.decision]:
            with (
                self.subTest(command=args[0]),
                self.assertRaises(SystemExit) as rejected,
            ):
                self.invoke(*args, *self.hosted, "--exec")
            self.assertEqual(rejected.exception.code, 2)
            self.invoke(*args, "--execute", status=2)
        self.invoke(
            *self.review[0][0],
            *self.hosted,
            "--execute",
            "--reviewer-model",
            PROVIDERS["gemini"][0],
            status=2,
        )
        self.invoke(
            *self.review[1][0], *self.hosted, "--execute", "--batch-size", 0, status=2
        )
        del os.environ["OPENAI_API_KEY"]
        for args in [*(a for a, _ in self.review), self.decision]:
            _, log = self.invoke(*args, *self.hosted, "--execute", status=2)
            self.assertIn("OPENAI_API_KEY", log)
        self.open.assert_not_called()

    def test_failure_on_second_call_discards_private_partial_report(self):
        args, _ = self.review[1]
        self.reply.read.side_effect = [
            response("1 A 1\n2 B 2"),
            TimeoutError(KEY + " secret island"),
        ]
        path = self.root / "partial.json"
        out, log = self.invoke(
            *args,
            *self.hosted,
            "--reviewer-model",
            REVIEWER,
            "--execute",
            "--json",
            path,
            status=2,
        )
        self.assertEqual(out, "")
        self.assertIn("reserve", log)
        self.assertEqual(self.open.call_count, 2)
        self.assertFalse(path.exists())

    def test_decision_plan_repeat_execute_regrade_and_reject(self):
        options = [*self.decision, *self.hosted, "--repeats", 2]
        out, _ = self.invoke(*options, "--json", "-")
        plan = json.loads(out)
        prompts = plan_decision(self.case, repeats=2)
        self.assertEqual(plan["requests"], 10)
        client = OpenAI(PRIMARY, budget=1)
        self.assertAlmostEqual(
            plan["upper_usd"], math.fsum(client.estimate(s) for s in prompts)
        )
        self.invoke(*options, "--check", status=2)
        self.open.assert_not_called()
        self.reply.read.side_effect = [response(text) for text in "AABAXAABAX"]
        path = self.root / "decision-result.json"
        out, _ = self.invoke(*options, "--check", "--execute", "--json", path)
        self.assertIn("PASS", out)
        self.assertEqual(
            [json.loads(c.args[0].data)["input"] for c in self.open.call_args_list],
            prompts,
        )
        saved = self.load_private(path)
        self.assertNotIn("Alder", repr(saved))
        replay = [*self.decision, "--observations", path]
        del os.environ["OPENAI_API_KEY"]
        out, _ = self.invoke(*replay, "--check", "--json", "-")
        self.assertTrue(json.loads(out)["passed"])
        saved["codes"][2] = None
        self.save(path.name, saved)
        rejected = self.root / "check.json"
        self.invoke(*replay, "--check", "--json", rejected, status=1)
        self.assertEqual(self.load_private(rejected)["invalid"], 1)
        self.invoke(*replay)
        for flag in [
            ("--model", PRIMARY),
            ("--budget", 1),
            ("--repeats", 2),
            ("--execute",),
        ]:
            self.invoke(*replay, *flag, status=2)
        self.case["question"] += " Why?"
        self.save(self.casepath.name, self.case)
        self.invoke(*replay, status=2)
        self.assertEqual(self.open.call_count, 10)

    def test_no_overwrite_and_no_missing_output_directory(self):
        for args in [
            *([*a, *self.hosted, "--execute"] for a, _ in self.review),
            [*self.decision, *self.hosted, "--execute"],
            ["contrast", self.losses],
        ]:
            self.invoke(*args, "--json", self.source, status=2)
            self.invoke(
                *args, "--json", self.root / "missing" / "report.json", status=2
            )
        self.assertEqual(self.source.read_bytes(), SOURCE.encode("utf-8-sig"))
        self.open.assert_not_called()

    def test_contrast_offline_and_local_model_have_same_report(self):
        path = self.root / "contrast.json"
        out, _ = self.invoke("contrast", self.losses, "--json", path)
        report = self.load_private(path)
        self.assertIn("H_TR", out)
        self.assertEqual(report["weighted"], 0.25)
        self.assertLess(report["contrast"], 0)
        self.invoke("contrast", self.losses, "--template", "plain", status=2)
        raw = self.save(
            "local.json",
            {
                "reference": "ref",
                "prompt": SOURCE,
                "units": [
                    {"id": "destination", "weight": 2, "pairs": [["target", "foil"]]}
                ],
            },
        )
        weights = self.root / "example.gguf"

        def score(prefix, units):
            values = [4, 5] if prefix == "ref" else [3, 2]
            return [values[int(units[0] == "foil")]]

        with patch("contributionbench.gguf.GGUFScorer") as local:
            local.return_value.__enter__.return_value = score
            output, _ = self.invoke(
                "contrast",
                raw,
                "--template",
                "plain",
                "--model",
                weights,
                "--json",
                "-",
            )
            local.assert_called_once_with(weights, template="plain")
        self.assertEqual(json.loads(output), report)
        self.assertNotIn("secret island", output)
        self.open.assert_not_called()

    def test_rescore_saved_reviews_keeps_text_private(self):
        files = Path("examples/ideas")
        args = (
            "evidence",
            "--reference-review",
            files / "reference-review.json",
            "--prompt-review",
            files / "prompt-review.json",
            "--model",
            "mock.gguf",
        )
        with patch("contributionbench.gguf.GGUFScorer") as local:
            model = local.return_value.__enter__.return_value
            model.side_effect = [[8], [4]]
            output, _ = self.invoke(*args, "--json", "-")
            r = json.loads(output)
            self.assertEqual(r["parts"]["new_support"], 0.5)
            self.assertEqual(r["weighted"], 0.5)
            self.assertEqual(model.call_count, 2)
            self.assertNotIn("Alder", output)
            self.assertNotIn("reference_review", r)
            self.invoke(*args, "--weights", files / "checklist.json", status=2)
        self.open.assert_not_called()
