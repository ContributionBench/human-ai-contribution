import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.resources import files
from pathlib import Path
from unittest import mock

from contributionbench.calculator import calculator_html
from contributionbench.cli import main


class CalculatorTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(d.name)

    def cli(self, *args, ok=True):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(main(list(args)), 0 if ok else 2, err.getvalue())
        return out.getvalue() if ok else err.getvalue()

    def test_standalone(self):
        self.cli("calculator", "--html", "page.html")
        page = Path("page.html").read_text(encoding="utf-8")
        self.assertEqual(calculator_html(), page)
        self.assertIn("connect-src 'none'", page)
        self.assertIn("globalThis.estimateInfluence", page)
        self.assertNotIn("<script src=", page)
        for token in (
            "__ESTIMATOR__",
            "__PAIRS__",
            "__LIVE__",
            "__CONNECT__",
            "__TEMPLATE__",
        ):
            self.assertNotIn(token, page)
        self.cli("calculator", "--html", "page.html", ok=False)
        self.cli("calculator", "--context", "99", ok=False)
        self.cli("calculator", "--html", "no.html", "--model", "x", ok=False)
        self.assertFalse(Path("no.html").exists())

    @mock.patch("webbrowser.open")
    def test_launch_and_retry(self, launch):
        Path("influence.html").write_text("unrelated", encoding="utf-8")
        for _ in range(2):
            self.cli("calculator")
            launch.assert_called_with(Path("influence-2.html").resolve().as_uri())
        self.assertEqual(Path("influence.html").read_text(), "unrelated")
        self.assertFalse(Path("influence-3.html").exists())

    @unittest.skipUnless(
        shutil.which("node"), "Install Node to check the inline scripts"
    )
    def test_scripts_parse(self):
        for live in (False, True):
            page = calculator_html(live=live)
            scripts = re.findall(r"<script>(.*?)</script>", page, re.DOTALL)
            self.assertEqual(len(scripts), 2)
            subprocess.run(
                ["node", "--check", "-"],
                input="\n".join(scripts),
                check=True,
                text=True,
                encoding="utf-8",
                timeout=15,
            )

    def test_saved_pairs(self):
        path = files("contributionbench").joinpath("fixtures", "pairs.json")
        pairs = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(any(x.get("baseline") for x in pairs))
        self.assertEqual(len(pairs), 4)
        for x in pairs:
            self.assertEqual(len(x["models"]), 3)
            for result in x["models"].values():
                parts = result["passages"]
                self.assertEqual("".join(p["text"] for p in parts), x["output"])
                for k in ("baseline_nats", "prompt_nats", "tokens"):
                    self.assertAlmostEqual(sum(p[k] for p in parts), result[k])
                self.assertAlmostEqual(result["score"], sum(p["impact"] for p in parts))
                self.assertAlmostEqual(
                    result["score"], 1 - result["prompt_nats"] / result["baseline_nats"]
                )

    @mock.patch("contributionbench.server.serve")
    @mock.patch("contributionbench.gguf.GGUFScorer")
    def test_live_mode(self, model, serve):
        model.return_value.__enter__.return_value.template = "plain"
        self.cli(
            "calculator", "--template", "plain", "--model", "file.gguf", "--no-open"
        )
        page = serve.call_args.args[0]
        self.assertIn("connect-src 'self'", page)
        self.assertIn('template="plain"', page)
        self.assertFalse(serve.call_args.kwargs["open_browser"])

    @mock.patch("contributionbench.gguf.GGUFScorer")
    def test_score_files_and_privacy(self, model):
        for name, value in [
            ("a", "PRIVATE_PROMPT"),
            ("b", "PRIVATE_REPLY.\r\nSecond line."),
            ("c", "PRIVATE_BASE"),
        ]:
            Path(name).write_bytes(value.encode("utf-8"))
        history = []

        def score(prompt, units):
            history.append((prompt, "".join(units)))
            return [3, 5] if prompt == "PRIVATE_BASE" else [0, 4]

        model.return_value.__enter__.return_value = score
        args = (
            "score",
            "--prompt-file",
            "a",
            "--output-file",
            "b",
            "--baseline-file",
            "c",
            "--model",
            "file.gguf",
        )
        result = self.cli(*args, "--json")
        self.assertNotIn("PRIVATE", result)
        self.assertNotIn("Second line", result)
        self.assertEqual(json.loads(result)["score"], 0.5)
        self.assertEqual(
            history,
            [
                ("PRIVATE_" + x, "PRIVATE_REPLY.\r\nSecond line.")
                for x in ("BASE", "PROMPT")
            ],
        )
        self.assertIn("+50.00%", self.cli(*args))
        Path("a").write_text("x" * 20001)
        self.assertIn("20,000", self.cli(*args, ok=False))
