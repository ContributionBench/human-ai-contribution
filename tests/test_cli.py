import contextlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from contributionbench.cli import main

ROOT = Path(__file__).resolve().parents[1]


class CliTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.case = self.work / "case.json"
        self.run_cli("init", self.case)

    def run_cli(self, *args, status=0):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = main([str(a) for a in args])
        self.assertEqual(rc, status, err.getvalue())
        return out.getvalue(), err.getvalue()

    def test_demos(self):
        for model in ["smol", "q3", "q25"]:
            path = self.work / (model + ".html")
            data = json.loads(
                self.run_cli("demo", "--example", model, "--html", path, "--json", "-")[
                    0
                ]
            )
            self.assertEqual(data["evaluations"], 8)
            self.assertAlmostEqual(
                sum(a["weighted"] for a in data["attributions"]), data["weighted"]
            )
            self.assertIn("Content-Security-Policy", path.read_text(encoding="utf-8"))
            self.assertNotIn("QZ8472", path.read_text(encoding="utf-8"))

    def test_observations(self):
        out = self.run_cli(
            "run",
            ROOT / "examples/route.json",
            "--observations",
            ROOT / "examples/answers.json",
            "--method",
            "exact",
            "--json",
            "-",
        )[0]
        data = json.loads(out)
        self.assertEqual(data["weighted"], 1)
        self.assertAlmostEqual(data["attributions"][0]["weighted"], 2 / 3)

    def test_trace_roundtrip_and_privacy(self):
        path = self.work / "trace.json"
        expected = self.run_cli("demo", "--trace", path, "--json", "-")[0]
        self.assertNotIn("QZ8472", path.read_text())
        self.assertNotIn("Atlas", expected)
        self.assertEqual(
            self.run_cli(
                "run",
                self.case,
                "--observations",
                path,
                "--method",
                "exact",
                "--json",
                "-",
            )[0],
            expected,
        )
        self.case.write_text(self.case.read_text().replace("Atlas", "Other"))
        self.run_cli("run", self.case, "--observations", path, status=2)

    def test_plan_to_jsonl(self):
        f = self.work / "export.jsonl"
        self.run_cli("plan", self.case, "--prompts", f)
        if os.name == "posix":
            self.assertEqual(f.stat().st_mode & 0o077, 0)
        rows = [json.loads(l) for l in f.read_text().splitlines()]
        self.assertEqual(len(rows), 5)
        self.assertNotIn("QZ8472", rows[0]["prompt"])
        self.assertIn("QZ8472", rows[1]["prompt"])
        for row in rows:
            row["answers"] = {
                "plan": "Atlas",
                "code": "QZ8472" if "QZ8472" in row.pop("prompt") else None,
            }
        f.write_text("".join(json.dumps(row) + "\n" for row in rows))
        out = self.run_cli("run", self.case, "--observations", f, "--json", "-")[0]
        self.assertEqual(json.loads(out)["gains"], [0, 1])
        self.run_cli(
            "run", self.case, "--observations", f, "--method", "exact", status=2
        )

    def test_bad_or_conflicting_options(self):
        path = self.work / "new"
        for args in [
            ["demo", "--html", path, "--trace", path],
            ["demo", "--json", self.case],
            ["init", self.case],
            ["plan", self.case, "--max-evals", 3, "--prompts", path],
            ["run", self.case, "--model", "no-file", "--max-tokens", 2],
            ["run", self.case, "--observations", self.case, "--generate"],
            ["run", self.case, "--observations", self.case, "--template", "plain"],
            [
                "run",
                self.case,
                "--model",
                "no-file",
                "--method",
                "exact",
                "--max-evals",
                3,
            ],
        ]:
            self.run_cli(*args, status=2)
        self.assertFalse(path.exists())
        self.assertIn("Atlas", self.case.read_text())

    def test_line_scoring_fails_truncated_responses(self):
        class Fake:
            truncated = True

            def __init__(self, *args, **kw):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def __call__(self, prompt):
                if "QZ8472" in prompt:
                    return "Atlas\nQZ8472\nextra"
                return "unknown"

        with mock.patch.dict(
            "sys.modules", {"contributionbench.generate": mock.Mock(GGUFGenerator=Fake)}
        ):
            out, err = self.run_cli(
                "run", self.case, "--model", "dummy", "--generate", "--json", "-"
            )
            self.assertEqual(json.loads(out)["full"], [0, 0])
            self.assertEqual(len(json.loads(out)["truncated_masks"]), 5)
            self.assertIn("Truncated: 5", err)
            self.assertIn("mismatches: 5", err)

    def test_jsonl_trace_replay(self):
        path = self.work / "example.jsonl"
        example = self.run_cli("demo", "--trace", path, "--json", "-")[0]
        self.assertEqual(len(path.read_text().splitlines()), 8)
        result = self.run_cli(
            "run", self.case, "--observations", path, "--method", "exact", "--json", "-"
        )[0]
        self.assertEqual(example, result)

    def test_jsonl_unicode_and_precision(self):
        answers = self.work / "responses.jsonl"
        self.case.write_text(
            json.dumps(
                {
                    "instruction": "task",
                    "fields": {"a": "1"},
                    "units": {
                        "first": {"text": "a\u2028b", "weight": 9899},
                        "second": {"text": "b", "weight": 101},
                    },
                }
            )
        )
        rows = [
            {"mask": str(i), "answers": {"first": "a\u2028b", "second": "b"}}
            for i in range(2)
        ]
        answers.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows),
            encoding="utf-8",
        )
        data = self.run_cli("run", self.case, "--observations", answers, "--json", "-")[
            0
        ]
        self.assertEqual(json.loads(data)["full"], [1, 1])
        answers.write_text(
            "\n".join(
                json.dumps({"mask": str(i), "losses": {"first": 1, "second": 0}})
                for i in range(2)
            )
        )
        self.assertIn(
            "<99%", self.run_cli("run", self.case, "--observations", answers)[0]
        )

    def test_selection_only_exports_on_request(self):
        path = self.work / "picked.txt"
        data = self.run_cli(
            "select",
            ROOT / "examples/lookup.json",
            "--observations",
            ROOT / "examples/gates.json",
            "--write-prompt",
            path,
            "--json",
        )[0]
        self.assertNotIn("F5", data)
        self.assertEqual(json.loads(data)["mask"], "10")
        self.assertIn("gate 17", path.read_text())
        self.assertNotIn("gate 24", path.read_text())
