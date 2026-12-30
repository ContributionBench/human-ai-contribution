"""The same prompt, grade and decision policy through Python, API and replay."""

import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from contributionbench import PromptBlocks, decompose, optimize_prompt
from contributionbench.cli import main
from contributionbench.suite_report import markdown, render_suite


def case(name, split):
    return {
        "id": name,
        "input": "private-" + name,
        "expected": {"key": "PRIVATE-KEY"},
        "protected": [],
        "split": split,
    }


class PromptProjects(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.source = "Return one code.\n\nRemovable context."
        self.blocks = decompose(self.source)
        self.cases = [case("dev1", "dev"), case("v1", "verify"), case("v2", "verify")]
        self.path = self.dir / "blocks.json"
        self.tests = self.dir / "cases.json"
        self.trace = self.dir / "out.jsonl"
        self.cut = self.dir / "shorter.txt"
        self.write()

    def write(self):
        self.path.write_text(json.dumps(self.blocks.to_dict()), encoding="utf8")
        self.tests.write_text(json.dumps(self.cases), encoding="utf8")

    def replay(self, *flags, code=0):
        out, err = io.StringIO(), io.StringIO()
        args = [
            "optimize",
            str(self.path),
            "--tests",
            str(self.tests),
            "--observations",
            str(self.trace),
            "--json",
            "-",
            *flags,
        ]
        with (
            redirect_stderr(err),
            redirect_stdout(out),
            patch("contributionbench.hosted._post", side_effect=AssertionError),
        ):
            self.assertEqual(main(args), code, err.getvalue())
        self.assertNotIn("PRIVATE-KEY", out.getvalue() + err.getvalue())
        return json.loads(out.getvalue()) if code != 2 else None

    def test_python_predictor_gets_only_exact_rendered_text(self):
        sent = []

        def predict(text):
            sent.append(text)
            return "WRONG" if text == "Return one code.\nprivate-v2" else "PRIVATE-KEY"

        result = optimize_prompt(
            self.blocks,
            self.cases,
            predict,
            trace_path=self.trace,
            max_drop=0.5,
            min_score=0.5,
            repeats=2,
            workers=2,
        )
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["selected_cost"], len("Return one code."))
        self.assertCountEqual(
            sent,
            [
                prefix + "\n" + c["input"]
                for c in self.cases
                for prefix in (self.source, "Return one code.")
            ]
            * 2,
        )
        data = self.trace.read_text(encoding="utf8")
        self.assertEqual(len(data.splitlines()), 1)
        for marker in ("PRIVATE-KEY", "private-v2", "Removable context"):
            self.assertNotIn(
                marker,
                data + json.dumps(result) + render_suite(result) + markdown(result),
            )
        trace = json.loads(data)
        self.assertEqual(trace["schema"], "contributionbench.suite.v2")
        self.assertEqual(
            trace["policy"], {"min_score": 0.5, "max_drop": 0.5, "mask": "0"}
        )
        self.assertIsNone(trace["settings"])
        self.assertEqual(result["source"], "callback")
        restored = self.replay("--require-cut", "--write-prompt", str(self.cut))
        self.assertEqual(restored["source"], "replay")
        self.assertEqual(restored, dict(result, source="replay"))
        self.assertEqual(self.cut.read_text(encoding="utf8"), "Return one code.")
        for flag, value in [
            ("--max-drop", "0.2"),
            ("--min-score", "0"),
            ("--repeats", "1"),
            ("--max-masks", "2"),
        ]:
            self.replay(flag, value, code=2)
        fn = Mock()
        with self.assertRaises(ValueError):
            optimize_prompt(self.blocks, self.cases, fn, trace_path=self.trace)
        fn.assert_not_called()

    def test_replay_rejects_invalid_metadata_and_frozen_mask(self):
        optimize_prompt(
            self.blocks, self.cases, lambda text: "PRIVATE-KEY", trace_path=self.trace
        )
        data = json.loads(self.trace.read_text())
        for new in [
            {"settings": {"max_tokens": 16, "effort": "low"}},
            {"settings": {"private": "PRIVATE-KEY"}},
            {"version": "invalid"},
            {"version": None},
            {"policy": None},
            {"policy": {}},
            *[
                {"policy": dict(data["policy"], **d)}
                for d in [
                    {"mask": "1"},
                    {"mask": "x"},
                    {"min_score": True},
                    {"max_drop": 1.1},
                ]
            ],
        ]:
            self.trace.write_text(json.dumps({**data, **new}))
            self.replay("--write-prompt", str(self.cut), code=2)
            self.assertFalse(self.cut.exists())

    def test_precision_of_replayed_thresholds(self):
        optimize_prompt(
            self.blocks,
            self.cases,
            lambda _: "PRIVATE-KEY",
            trace_path=self.trace,
            min_score=0.5,
            max_drop=0.5,
        )
        source = self.trace.read_text(encoding="utf-8")
        for key, value in [
            ("min_score", "0.50000000000000001"),
            ("max_drop", "0.49999999999999999"),
        ]:
            raw = source.replace(f'"{key}": 0.5', f'"{key}": {value}')
            self.assertNotEqual(raw, source)
            self.trace.write_text(raw, encoding="utf-8")
            self.replay(code=2)
        self.trace.write_text(source, encoding="utf-8")
        self.assertEqual(
            self.replay("--min-score", "0.50", "--max-drop", "5e-1")["status"],
            "verified",
        )

    def test_empty_evidence_never_exports_or_passes_ci(self):
        for split in ("both", "verification"):

            def predict(text, phase=split):
                return (
                    "PRIVATE-KEY"
                    if phase == "verification" and text.endswith("dev1")
                    else ""
                )

            result = optimize_prompt(
                self.blocks, self.cases, predict, trace_path=self.trace
            )
            self.assertIn("no checks passed", markdown(result))
            self.assertNotIn("95% case bootstrap", markdown(result))
            data = self.replay("--check", "--write-prompt", str(self.cut), code=1)
            self.assertEqual(data["status"], "rejected")
            self.assertEqual(data["verify"]["passed"], 0)
            self.assertFalse(self.cut.exists())
            self.trace.unlink()

    def test_return_codes_and_no_preview_success(self):
        optimize_prompt(
            self.blocks,
            self.cases,
            lambda t: "PRIVATE-KEY" if "Removable" in t else "wrong",
            trace_path=self.trace,
        )
        self.assertEqual(self.replay("--check")["status"], "unchanged")
        self.replay("--require-cut", code=1)
        for gate in ("--check", "--require-cut"):
            with (
                redirect_stderr(io.StringIO()),
                patch("contributionbench.hosted._post", side_effect=AssertionError),
            ):
                self.assertEqual(
                    main(
                        [
                            "optimize",
                            str(self.path),
                            "--tests",
                            str(self.tests),
                            "--model",
                            "gpt-6-luna",
                            "--budget",
                            "1",
                            gate,
                        ]
                    ),
                    2,
                )

    def test_legacy_console_does_not_turn_success_into_export_error(self):
        optimize_prompt(
            self.blocks, self.cases, lambda t: "PRIVATE-KEY", trace_path=self.trace
        )
        p = subprocess.run(
            [
                sys.executable,
                "-B",
                "-S",
                "-m",
                "contributionbench",
                "optimize",
                str(self.path),
                "--tests",
                str(self.tests),
                "--observations",
                str(self.trace),
                "--require-cut",
                "--markdown",
                str(self.dir / "summary.md"),
            ],
            env={**os.environ, "PYTHONIOENCODING": "cp1252"},
            capture_output=True,
            check=False,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn(b"VERIFIED", p.stdout)
        self.assertIn("→", (self.dir / "summary.md").read_text(encoding="utf8"))

    def test_multiline_inputs_cannot_repeat_development_prompt(self):
        self.blocks = PromptBlocks.from_dict(
            {
                "blocks": [
                    {"id": "start", "locked": True, "text": "Read."},
                    {"id": "rule", "locked": False, "text": "\nApply."},
                ]
            }
        )
        self.cases[1]["input"] = "Apply.\nprivate-dev1"
        predict = Mock()
        with self.assertRaisesRegex(ValueError, "identical across splits"):
            optimize_prompt(self.blocks, self.cases, predict)
        predict.assert_not_called()

    def test_fixed_policy_before_callbacks(self):
        original = list(self.cases)

        def call(text):
            self.cases.clear()
            return "PRIVATE-KEY"

        r = optimize_prompt(self.blocks, self.cases, call, trace_path=self.trace)
        self.assertEqual(self.cases, [])
        self.assertEqual(self.replay()["fingerprint"], r["fingerprint"])
        self.assertEqual(r["verify"]["case_count"], len(original) - 1)
