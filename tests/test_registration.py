"""Check the four published registration traces with no model calls."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from contributionbench.cli import main


class RegistrationTests(unittest.TestCase):
    def test_registration_offline(self):
        folder = Path(__file__).resolve().parents[1] / "examples" / "registration"
        blocks = folder / "blocks.json"
        cases = folder / "cases.json"
        source = json.loads(blocks.read_text(encoding="utf-8"))["blocks"]
        expected = "".join(b["text"] for b in source if b["id"] != "background")
        models = ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"]
        for model in models:
            with self.subTest(model=model), TemporaryDirectory() as d:
                prompt = Path(d) / "shorter.txt"
                trace = folder / (model + ".trace.json")
                args = [
                    "optimize",
                    str(blocks),
                    "--tests",
                    str(cases),
                    "--observations",
                    str(trace),
                    "--write-prompt",
                    str(prompt),
                    "--check",
                    "--json",
                    "-",
                ]
                with (
                    redirect_stdout(io.StringIO()) as out,
                    redirect_stderr(io.StringIO()),
                    patch("contributionbench.hosted._post", side_effect=AssertionError),
                ):
                    self.assertEqual(main(args), 0)
                result = json.loads(out.getvalue())
                self.assertEqual(result["model"], model)
                self.assertEqual(result["status"], "verified")
                self.assertEqual(result["mask"], "110")
                self.assertEqual(result["evaluations"], 176)
                self.assertEqual(result["verify"]["case_count"], 12)
                self.assertEqual(result["verify"]["score"], 1)
                self.assertEqual(result["verify"]["full_score"], 1)
                self.assertEqual(result["full_cost"], 683)
                self.assertEqual(result["selected_cost"], 507)
                self.assertEqual(prompt.read_bytes(), expected.encode())
