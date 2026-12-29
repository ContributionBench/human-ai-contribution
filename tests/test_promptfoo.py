"""Promptfoo import should never silently change a grader or print a test."""

import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from contributionbench.cli import main

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "promptfoo"
PRIVATE = "PRIVATE-CONTENT"
TEST = {"vars": {"input": PRIVATE}, "assert": [{"type": "equals", "value": "YES"}]}


class ImportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "cases.jsonl"
        self.dev = self.root / "dev.csv"
        self.verify = self.root / "verify.csv"
        self.verify.write_text("input,__expected\nVerify,YES\n", encoding="utf-8")

    def invoke(self, *flags, status=0):
        args = [
            "import-promptfoo",
            "--dev",
            self.dev,
            "--verify",
            self.verify,
            "--out",
            self.out,
            *flags,
        ]
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(list(map(str, args)))
        self.assertEqual(rc, status, err.getvalue())
        self.assertNotIn(PRIVATE, out.getvalue() + err.getvalue())
        if status:
            self.assertIn("contributionbench:", err.getvalue())
        else:
            return [
                json.loads(line)
                for line in self.out.read_text(encoding="utf-8").split("\n")
                if line
            ]

    @unittest.skipUnless(os.name == "posix", "POSIX permissions")
    def test_private_import_even_with_permissive_umask(self):
        self.dev.write_text("input,__expected\nDev,YES\n", encoding="utf-8")
        previous = os.umask(0o022)
        try:
            self.invoke()
        finally:
            os.umask(previous)
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o600)

    def denied(self, *flags):
        self.invoke(*flags, status=2)
        self.assertFalse(self.out.exists())

    def test_example_imports_and_previews_without_requests(self):
        self.dev, self.verify = EXAMPLE / "dev.csv", EXAMPLE / "verify.json"
        cases = self.invoke()
        self.assertEqual([c["split"] for c in cases], ["dev"] * 2 + ["verify"] * 2)
        self.assertEqual(
            [c["id"] for c in cases], ["dev0001", "dev0002", "verify0001", "verify0002"]
        )
        self.assertEqual(cases[0]["expected"], {"answer": "SHIPPING"})
        self.assertEqual(cases[-1]["expected"], {"answer": "BILLING"})
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            status = main(
                [
                    "optimize",
                    str(EXAMPLE / "prompt.md"),
                    "--tests",
                    str(self.out),
                    "--model",
                    "gpt-6-luna",
                    "--budget",
                    "1",
                    "--json",
                    "-",
                ]
            )
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(out.getvalue())["max_requests"], 8)

    def test_bom_multiline_quoted_csv_and_json_array_custom_variable(self):
        self.dev.write_bytes(
            '\ufeff__expected,question\r\n"equals: A,B","a, ""b""\r\n猫"\r\n'.encode()
        )
        self.verify = self.root / "verify.json"
        self.verify.write_text(
            json.dumps([{**TEST, "vars": {"question": PRIVATE}}]), encoding="utf-8"
        )
        self.denied()
        cases = self.invoke("--input-var", "question")
        self.assertEqual(cases[0]["input"], 'a, "b"\r\n猫')
        self.assertEqual(cases[0]["expected"], {"answer": "A,B"})
        self.assertEqual(cases[1]["input"], PRIVATE)
        first = self.out.read_bytes()
        self.invoke("--input-var", "question", status=2)
        self.assertEqual(self.out.read_bytes(), first)
        self.out = self.root / "again.ndjson"
        self.invoke("--input-var", "question")
        self.assertEqual(self.out.read_bytes(), first)

    def test_reject_csv_ambiguous_assertions_and_structural_errors(self):
        for row in [
            "",
            "input,__expected\n",
            "input,__expected,__expected\nx,1,2",
            "input,__expected,__expected2\nx,1,2",
            "input,__expected,__suffix\nx,1,2",
            "input,__expected,other\nx,1,2",
            "input,__expected\nx",
            "input,__expected\nx,y,z",
            'input,__expected\n"unterminated,yes',
            'input,__expected\nx,"yes\nno"',
            "input,__expected\nx,YES\nx,NO",
            "input,__expected\n Verify ,NO",
            *[
                f"input,__expected\n{PRIVATE},{answer}"
                for answer in (
                    "",
                    "equals:",
                    "contains: OK",
                    "similar(0.8):x",
                    "is-json",
                    "cost",
                    "javascript: true",
                    "equals: {{var}}",
                    "equals: file://a",
                )
            ],
        ]:
            with self.subTest(case=row):
                self.dev.write_text(row, encoding="utf-8")
                self.denied()
        self.dev.write_bytes(b"input,__expected\nx,\xff")
        self.denied()

    def test_reject_json_any_lossy_conversion_or_dynamic_value(self):
        self.dev = self.root / "dev.json"
        check = TEST["assert"][0]
        for change in [
            {"options": {"repeat": 2}},
            {"providers": ["provider"]},
            {"prompts": ["prompt"]},
            {"vars": {"input": PRIVATE, "extra": "x"}},
            {"vars": {}},
            *[
                {"vars": {"input": value}}
                for value in (None, 1, ["a"], "", "file://a", "{% if x %}", "{{x}}")
            ],
            {"assert": []},
            {"assert": check},
            {"assert": [check, check]},
            {"assert": [{**check, "weight": 1}]},
            {"assert": [{**check, "type": "contains"}]},
            *[
                {"assert": [{**check, "value": value}]}
                for value in (True, 3, None, {}, " ", "x\ny", "x\u2028y", "{{x}}")
            ],
        ]:
            with self.subTest(change=change):
                self.dev.write_text(json.dumps([{**TEST, **change}]), encoding="utf-8")
                self.denied()
        for source in ["[]", json.dumps({"tests": [TEST]}), '[{"vars":1,"vars":2}]']:
            self.dev.write_text(source, encoding="utf-8")
            self.denied()

    def test_no_partial_output_or_yaml(self):
        self.dev = self.root / "dev.jsonl"
        self.dev.write_text(json.dumps(TEST) + "\n" + PRIVATE, encoding="utf-8")
        self.denied()
        self.dev.write_text(json.dumps(TEST), encoding="utf-8")
        self.verify = self.root / "verify.yaml"
        self.verify.write_text("- vars: " + PRIVATE, encoding="utf-8")
        self.denied()
        self.verify = EXAMPLE / "verify.json"
        self.assertEqual(len(self.invoke()), 3)
        self.out = self.root / "invalid.jsonl"
        self.denied("--input-var", "__expected")
        self.out = self.root / "wrong.json"
        self.denied()
