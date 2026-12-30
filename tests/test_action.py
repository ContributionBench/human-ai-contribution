"""Run the isolated Action entry point with local files and no credentials."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from contributionbench import decompose, optimize_prompt

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_candidate.py"


class ActionTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "checkout with spaces"
        self.root.mkdir()
        self.env = {
            "GITHUB_WORKSPACE": str(self.root),
            "GITHUB_STEP_SUMMARY": str(self.root.parent / "summary"),
            "CB_PROMPT": "original prompt.md",
            "CB_TESTS": "cases.json",
            "CB_OBSERVATIONS": "trace.json",
            "CB_CANDIDATE": "candidate.txt",
        }
        self.prompt = "Private instruction 猫.\r\n\r\nUseful hint."
        self.cases = [
            {
                "id": "private-id-" + split,
                "input": "private-input-" + split,
                "split": split,
                "expected": {"private-label": "YES", "private-code": "R7"},
            }
            for split in ("dev", "verify")
        ]
        self.candidate = self.root / self.env["CB_CANDIDATE"]
        self.blocks = decompose(self.prompt)
        (self.root / self.env["CB_PROMPT"]).write_bytes(self.prompt.encode())
        (self.root / self.env["CB_TESTS"]).write_text(
            json.dumps(self.cases), encoding="utf-8"
        )
        self.candidate.write_bytes(self.blocks.prompt("0").encode())

    def record(self, predict):
        optimize_prompt(
            self.blocks,
            self.cases,
            predict,
            trace_path=self.root / self.env["CB_OBSERVATIONS"],
        )

    def run_action(self, succeeds=False, **inputs):
        summary = Path(self.env["GITHUB_STEP_SUMMARY"])
        summary.unlink(missing_ok=True)
        proc = subprocess.run(
            [sys.executable, "-I", "-S", str(SCRIPT)],
            check=False,
            env={**self.env, **inputs},
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=10,
        )
        report = summary.read_text(encoding="utf-8")
        self.assertEqual(proc.returncode, 0 if succeeds else 1, report)
        self.assertIn("passed" if succeeds else "failed", report.splitlines()[0])
        for hidden in ("private-", "Private instruction", "R7", str(self.root)):
            self.assertNotIn(hidden, proc.stdout + proc.stderr + report)
        self.assertEqual(proc.stderr, "")
        return report

    def test_isolation_and_exact_bytes(self):
        self.record(lambda _: "YES\nR7")
        (self.root / "contributionbench.py").write_text(
            "raise RuntimeError('wrong checkout')", encoding="utf-8"
        )
        report = self.run_action(True, PYTHONPATH=str(self.root))
        self.assertIn("| Verification | 1 | 2/2 | 2/2 | +0.00 pp |", report)
        self.candidate.write_bytes(self.candidate.read_bytes() + b"\n")
        self.assertIn("candidate bytes differ", self.run_action())

    def test_action_floor_is_additional_to_frozen_policy(self):
        self.record(lambda p: "YES\nR7" if p.endswith("dev") else "YES\nNO")
        self.assertIn("Verification fell below", self.run_action())
        self.run_action(True, CB_MIN_SCORE="0.5")
        for value in ("0.50000000000000001", "NaN", "-1", "2", ""):
            self.run_action(CB_MIN_SCORE=value)

    def test_unchanged_and_rejected_cannot_pass(self):
        self.record(lambda p: "YES\nR7" if "Useful hint" in p else "YES\nNO")
        self.assertIn("original was retained", self.run_action(CB_MIN_SCORE="0"))
        (self.root / "trace.json").unlink()
        self.record(
            lambda p: (
                "YES\nR7" if "Useful hint" in p or p.endswith("dev") else "YES\nNO"
            )
        )
        self.assertIn("protected check regressed", self.run_action(CB_MIN_SCORE="0"))

    def test_symlinks_cannot_change_the_parser_in_action_or_cli(self):
        self.record(lambda _: "YES\nR7")
        for name, role, valid in [
            ("same.txt", "PROMPT", True),
            ("wrong.json", "PROMPT", False),
            ("wrong.jsonl", "TESTS", False),
            ("wrong.ndjson", "TESTS", False),
        ]:
            key = "CB_" + role
            (self.root / name).symlink_to(self.env[key])
            self.run_action(valid, **{key: name})
            paths = {**self.env, key: name}
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-S",
                    "-m",
                    "contributionbench",
                    "optimize",
                    str(self.root / paths["CB_PROMPT"]),
                    "--tests",
                    str(self.root / paths["CB_TESTS"]),
                    "--observations",
                    str(self.root / paths["CB_OBSERVATIONS"]),
                    "--require-cut",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(proc.returncode, 0 if valid else 2, proc.stderr)
            if not valid:
                self.assertIn("symlink changes", proc.stderr)

    def test_invalid_paths_and_invalid_trace(self):
        self.record(lambda _: "YES\nR7")
        external = self.root.parent / "outside"
        external.write_bytes(self.candidate.read_bytes())
        (self.root / "link").symlink_to(external)
        for path in ("", ".", "missing", "../outside", "link", str(self.candidate)):
            self.assertIn("candidate input", self.run_action(CB_CANDIDATE=path))
        (self.root / "trace.json").write_text("private-bad-json", encoding="utf-8")
        self.assertIn("Replay failed", self.run_action())
