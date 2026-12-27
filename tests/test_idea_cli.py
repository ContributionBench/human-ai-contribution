"""Offline CLI checks for claim reviews, uptake, decision replay and contrast."""

import io
import json
import math
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from contributionbench.cli import main
from contributionbench.counterfactual import plan_decision
from contributionbench.evidence import rescore_htr
from contributionbench.hosted import OpenAI
from contributionbench.ideas import plan_ideas
from contributionbench.providers import PROVIDERS, client_for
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


def review_response(provider, text):
    model = PROVIDERS[provider][0]
    if provider == "openai":
        return response(text, model)
    if provider == "anthropic":
        body = {
            "model": model,
            "type": "message",
            "role": "assistant",
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": text}],
            "usage": {
                "input_tokens": 13,
                "output_tokens": 6,
                "service_tier": "standard",
            },
        }
    else:
        body = {
            "modelVersion": model,
            "candidates": [
                {"finishReason": "STOP", "content": {"parts": [{"text": text}]}}
            ],
            "usageMetadata": {
                "promptTokenCount": 13,
                "candidatesTokenCount": 6,
                "totalTokenCount": 19,
            },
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

    def test_cross_provider_plans_dispatch_to_the_right_models_with_separate_keys(self):
        credentials = {
            "openai": ("Authorization", "Bearer " + KEY),
            "anthropic": ("X-api-key", "second-claude-key"),
            "gemini": ("X-goog-api-key", "third-gemini-key"),
        }
        os.environ["ANTHROPIC_API_KEY"] = credentials["anthropic"][1]
        os.environ["GEMINI_API_KEY"] = credentials["gemini"][1]
        for first, second in permutations(PROVIDERS, 2):
            for args, texts in self.review:
                with self.subTest(command=args[0], first=first, second=second):
                    self.open.reset_mock()
                    options = [
                        *args,
                        "--batch-size",
                        1,
                        "--max-tokens",
                        128,
                        "--json",
                        "-",
                        "--provider",
                        first,
                        "--model",
                        PROVIDERS[first][0],
                        "--reviewer-provider",
                        second,
                        "--reviewer-model",
                        PROVIDERS[second][0],
                    ]
                    if first == "openai":
                        options.extend(("--effort", "low"))
                    with patch.dict(os.environ, {}, clear=True):
                        output, log = self.invoke(*options, "--budget", 1)
                    preview = json.loads(output)
                    self.assertEqual(preview["reviewer_provider"], second)
                    self.assertIn(f"to {first} and {second}", log)
                    self.assertIn("raw", log)
                    self.assertEqual(
                        "global inference" in log, "anthropic" in (first, second)
                    )
                    clients = [
                        client_for(p, PROVIDERS[p][0], budget=1, max_tokens=128)
                        for p in (first, second)
                    ]
                    expected = (
                        sum(
                            round(clients[i % 2].estimate(t) * 1e9)
                            for i, t in enumerate(texts)
                        )
                        / 1e9
                    )
                    self.assertEqual(preview["upper_usd"], expected)
                    self.invoke(
                        *options, "--budget", expected - 1e-9, "--execute", status=2
                    )
                    self.open.assert_not_called()
                    answers = ("1 A 1", "1 R 1", "2 B 2", "2 S 2")
                    self.reply.read.side_effect = [
                        review_response(p, t)
                        for p, t in zip((first, second) * 2, answers)
                    ]
                    output, log = self.invoke(
                        *options, "--budget", expected, "--execute"
                    )
                    result = json.loads(output)
                    self.assertIn(f"to {first} and {second}", log)
                    self.assertEqual(result["reviewer_provider"], second)
                    self.assertEqual(result["reviewer_model"], PROVIDERS[second][0])
                    ledgers = result["usage"]["by_model"]
                    self.assertEqual([r["provider"] for r in ledgers], [first, second])
                    self.assertEqual([r["requests"] for r in ledgers], [2, 2])
                    self.assertEqual(ledgers[1]["effort"], preview["reviewer_effort"])
                    self.assertLessEqual(result["usage"]["estimated_usd"], expected)
                    self.assertEqual(self.open.call_count, 4)
                    for i, call in enumerate(self.open.call_args_list):
                        provider = (first, second)[i % 2]
                        request = call.args[0]
                        for p, (header, key) in credentials.items():
                            self.assertEqual(
                                request.get_header(header),
                                key if provider == p else None,
                            )
                            self.assertNotIn(key, output + log)
                            self.assertNotIn(key.encode(), request.data)
                        body = json.loads(request.data)
                        if provider == "openai":
                            sent = body["input"]
                        elif provider == "anthropic":
                            sent = body["messages"][0]["content"]
                        else:
                            sent = body["contents"][0]["parts"][0]["text"]
                        self.assertEqual(sent, texts[i])
                    if args[0] == "ideas":
                        checked = rescore_htr(result, result, lambda *_: [2, 2])
                        self.assertEqual(checked["weighted"], 0)
                    else:
                        self.assertEqual(result["supported_share"], 0.75)

    def test_cross_provider_invalid_settings_and_credentials_block_the_first_call(self):
        options = [*self.review[0][0], *self.hosted, "--reviewer-provider", "anthropic"]
        self.invoke(*options, status=2)
        self.invoke(*options, "--reviewer-model", PRIMARY, "--execute", status=2)
        options.extend(("--reviewer-model", PROVIDERS["anthropic"][0]))
        path = self.root / "invalid.json"
        for key in (None, "", "private\nkey"):
            if key is not None:
                os.environ["ANTHROPIC_API_KEY"] = key
            _, log = self.invoke(*options, "--execute", "--json", path, status=2)
            self.assertIn("ANTHROPIC_API_KEY", log)
            self.assertFalse(path.exists())
        os.environ["ANTHROPIC_API_KEY"] = "valid-format"
        self.invoke(*options, "--execute", "--max-tokens", 65537, status=2)
        self.source.write_text("雨" * 15_000, encoding="utf8")
        self.invoke(*options, "--execute", status=2)
        self.open.assert_not_called()

    def test_printed_ceiling_is_exact_and_accepted_as_the_budget(self):
        files = Path("examples/ideas")
        for models, expected in (
            (["--model", "gpt-6.1-terra"], "0.008535000"),
            (["--model", PRIMARY, "--reviewer-model", "gpt-6.1-terra"], "0.004730250"),
        ):
            options = [
                "ideas",
                "--prompt",
                files / "prompt.txt",
                "--answer",
                files / "answer.txt",
                *models,
                "--json",
                "-",
            ]
            output, log = self.invoke(*options, "--budget", expected)
            self.assertIn("$" + expected, log)
            self.assertEqual(json.loads(output)["upper_usd"], float(expected))
            self.invoke(*options, "--budget", float(expected) - 1e-9, status=2)
        self.open.assert_not_called()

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

    def test_seeded_counterfactual_preview_execution_and_replay(self):
        options = [*self.decision, *self.hosted, "--repeats", 2, "--seed", 0]
        out, _ = self.invoke(*options, "--json", "-")
        self.assertEqual(json.loads(out)["seed"], 0)
        self.invoke(
            *self.decision, *self.hosted, "--seed", 2**63, "--execute", status=2
        )
        self.open.assert_not_called()
        prompts = plan_decision(self.case, repeats=2, seed=0)
        answers = dict(zip(plan_decision(self.case), "AABAX"))
        self.reply.read.side_effect = [response(answers[t]) for t in prompts]
        save = self.root / "seeded.json"
        self.invoke(*options, "--execute", "--check", "--json", save)
        report = self.load_private(save)
        self.assertEqual(report["seed"], 0)
        self.assertEqual(report["codes"], [answers[t] for t in prompts])
        self.assertEqual(
            [json.loads(c.args[0].data)["input"] for c in self.open.call_args_list],
            prompts,
        )
        replay = [*self.decision, "--observations", save, "--check", "--json", "-"]
        self.invoke(*replay, "--seed", 0, status=2)
        out, _ = self.invoke(*replay)
        self.assertEqual(json.loads(out)["order"], report["order"])
        self.assertEqual(self.open.call_count, 10)

    def test_unwritable_report_blocks_first_live_request(self):
        for args in [*(a for a, _ in self.review), self.decision]:
            with patch(
                "contributionbench.idea_cli.os.open", side_effect=PermissionError
            ):
                self.invoke(
                    *args,
                    *self.hosted,
                    "--execute",
                    "--json",
                    self.root / "private.json",
                    status=2,
                )
        self.open.assert_not_called()

    @unittest.skipUnless(os.name == "posix", "Replaces an open output path")
    def test_failed_run_removes_only_its_own_private_file(self):
        path = self.root / "report.json"

        def replace_and_fail(*args):
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(path.read_bytes(), b"")
            path.unlink()
            path.write_bytes(b"independent")
            raise TimeoutError

        self.reply.read.side_effect = replace_and_fail
        self.invoke(
            *self.review[0][0], *self.hosted, "--execute", "--json", path, status=2
        )
        self.assertEqual(path.read_bytes(), b"independent")
        self.assertEqual(self.open.call_count, 1)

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
