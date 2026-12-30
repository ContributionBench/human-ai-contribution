"""Round-trip JSON even on terminals that replace unencodable text."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from contributionbench import trace_ideas, trace_uptake
from contributionbench.cli import main


class ConsoleTests(unittest.TestCase):
    def command(self, argv, encoding="ascii", errors="strict"):
        data = io.BytesIO()
        stdout = io.TextIOWrapper(data, encoding=encoding, errors=errors)
        with redirect_stdout(stdout), redirect_stderr(io.StringIO()) as err:
            code = main(argv)
        stdout.flush()
        self.assertEqual(code, 0, err.getvalue())
        return data.getvalue().decode(encoding)

    def test_multilingual_reports(self):
        source = "城市是上海 🌉。"
        votes = lambda _: "1 A 1"
        review = lambda _: "1 R 1"
        ideas = trace_ideas(source, source, votes, reviewer=review)
        uptake = trace_uptake([{"id": "city", "text": source}], source, votes, reviewer=review)
        for report, args in [
            (ideas, ["ideas", "--prompt", "p.txt", "--answer", "a.txt"]),
            (uptake, ["uptake", "--ideas", "ideas.json", "--draft", "d.txt"]),
        ]:
            with patch("contributionbench.idea_cli._measure", return_value=report):
                for codec, policy in [("ascii", "strict"), ("cp1252", "replace")]:
                    actual = self.command([*args, "--json", "-"], codec, policy)
                    self.assertEqual(json.loads(actual), report)
                with TemporaryDirectory() as folder:
                    path = Path(folder, "report.json")
                    self.command([*args, "--json", str(path)])
                    text = path.read_text(encoding="utf-8")
                    self.assertIn(source, text)
                    self.assertEqual(json.loads(text), report)

    def test_ascii_summary_after_write(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        with TemporaryDirectory() as folder:
            path = Path(folder, "demo.json")
            self.command(["demo", "--json", str(path)])
            self.assertIn("mode", json.loads(path.read_text(encoding="utf-8")))
            selected = Path(folder, "selected.txt")
            self.command([
                "select", str(examples / "lookup.json"),
                "--observations", str(examples / "gates.json"),
                "--write-prompt", str(selected),
            ])
            self.assertTrue(selected.read_bytes())
