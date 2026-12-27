"""Opt-in CPU integration test using the four public routing cases."""

import hashlib
import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from contributionbench.cli import main

MODEL = os.environ.get("CONTRIBUTIONBENCH_TEST_GGUF")


@unittest.skipUnless(MODEL, "Set CONTRIBUTIONBENCH_TEST_GGUF to a local checkpoint")
class LocalPredictorTests(unittest.TestCase):
    def test_greedy_search_and_offline_replay(self):
        from examples.local_predictor import EXAMPLE, run
        from research.study.unit_archive import MODELS

        model = Path(MODEL).expanduser()
        digest = hashlib.sha256()
        with model.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        registered = {entry[3]: key for key, entry in MODELS.items()}
        self.assertIn(
            digest.hexdigest(), registered, "Use a registered GGUF checkpoint"
        )
        template = "qwen3" if registered[digest.hexdigest()] == "q3" else "chatml"

        def cli(*args):
            with (
                redirect_stdout(io.StringIO()) as out,
                redirect_stderr(io.StringIO()) as err,
            ):
                code = main(list(map(str, args)))
            self.assertEqual(code, 0, err.getvalue())
            return out.getvalue()

        with TemporaryDirectory() as directory:
            cases = Path(directory) / "cases.jsonl"
            trace = Path(directory) / "scores.json"
            cli(
                "import-promptfoo",
                "--dev",
                EXAMPLE.parent / "dev.csv",
                "--verify",
                EXAMPLE.parent / "verify.json",
                "--out",
                cases,
            )
            live, capped = run(model, template, cases, trace)
            saved = json.loads(trace.read_text(encoding="utf-8"))
            replay = json.loads(
                cli(
                    "optimize",
                    EXAMPLE,
                    "--tests",
                    cases,
                    "--observations",
                    trace,
                    "--json",
                    "-",
                )
            )
        # Kernel differences may change the mask and status. The replay of
        # this very run must still reproduce every measurement and decision.
        self.assertEqual(live.pop("source"), "callback")
        self.assertEqual(replay.pop("source"), "replay")
        self.assertEqual(live, replay)
        self.assertEqual(live["min_score"], 1)
        self.assertEqual(live["evaluations"], 8 if live["mask"] == "0" else 6)
        self.assertEqual(len(saved["rows"]), live["evaluations"])
        self.assertGreaterEqual(
            sum(r["scores"]["answer"] == 0 for r in saved["rows"]), capped
        )
        for row in saved["rows"]:
            self.assertEqual(set(row), {"id", "mask", "repeat", "scores"})
