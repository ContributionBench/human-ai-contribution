"""Replay every hosted code and local loss without network or model credentials."""

import hashlib
import json
import random
import shutil
import unittest
from pathlib import Path

from contributionbench import replay_decision
from contributionbench.idea_lab import ideas_html
from examples.ideas import check_bridge, demo, replay
from examples.ideas.design import FAMILIES, MODELS, cases


class IdeaExamples(unittest.TestCase):
    def test_paired_interval_tail_counts(self):
        # One synthetic family with no ties at either endpoint. Draw indices
        # independently of choices() and count the mass through each endpoint.
        diffs = [(i / 12) ** 5 for i in range(12)]
        rng = random.Random(40096)
        draws = [
            round(sum(diffs[int(12 * rng.random())] for _ in range(12)) / 12, 8)
            for _ in range(5000)
        ]
        lower, upper = replay.paired_ci(diffs)
        self.assertIn(lower, draws)
        self.assertIn(upper, draws)
        self.assertEqual(sum(x <= lower for x in draws), 125)
        self.assertEqual(sum(x <= upper for x in draws), 4875)

    def test_all_records(self):
        base = replay.ROOT
        for row in (base / "SHA256SUMS").read_text(encoding="utf8").splitlines():
            digest, name = row.split("  ")
            self.assertEqual(
                hashlib.sha256((base / name).read_bytes()).hexdigest(), digest
            )
        result = replay.results()
        self.assertEqual(result, replay.data("results.json"))
        self.assertEqual(check_bridge.results(), replay.data("bridge-results.json"))
        for m in MODELS:
            r = result["hosted"][m]
            self.assertEqual(
                (r["claims"]["n"], r["single"]["n"], r["decisions"]["n"]), (288, 24, 96)
            )
        for f in FAMILIES:
            batch = [c for c in cases() if c["family"] == f]
            self.assertEqual(len(batch), 12)
            self.assertEqual(
                sum(1 for c in batch if c["arms"][0]["expected"] == "A"), 6
            )
            self.assertEqual(len({c["order"] for c in batch}), 6)
        for rows in result["writing"].values():
            for counts in rows.values():
                self.assertEqual(sum(counts.values()), 48)

    def test_recorded_decision_and_measured_example(self):
        c = next(cases())
        data = replay.data("decision.json")
        self.assertEqual(data, {k: c[k] for k in data})
        result = replay.data("decision-result.json")
        self.assertEqual(replay_decision(data, result), result)
        self.assertEqual(
            result,
            replay.read_decision(
                c, MODELS[-1], replay.labels(replay.data("observations.json"))
            ),
        )
        q3 = replay.data("local-losses.json")["q3"]["rows"][0]["pairs"]
        self.assertEqual(replay.data("losses.json")[0]["pairs"], q3)
        self.assertEqual(
            json.loads(json.dumps(c["pairs"])),
            replay.data("contrast.json")["units"][0]["pairs"],
        )

    def test_html_stays_in_sync(self):
        html = ideas_html()
        self.assertEqual(html, Path("docs/ideas.html").read_text(encoding="utf8"))
        for token in (
            "//PASSAGE_SPLITTER//",
            "//IDEA_MANUAL//",
            "//IDEA_DATA//",
            "//IDEA_CORRECTIONS//",
            "//IDEA_PROTOCOL//",
        ):
            self.assertNotIn(token, html)

    @unittest.skipUnless(shutil.which("node"), "Node required for wording replay")
    def test_interactive_results_match_records(self):
        shown = json.loads(
            Path("contributionbench/fixtures/ideas.json").read_text(encoding="utf8")
        )
        measured = demo.build()
        self.assertEqual(len(shown["cases"]), 8)
        # Tiny platform differences in logarithms can affect the last decimal.
        for a, b in zip(shown["cases"], measured["cases"], strict=True):
            for x, y in zip(a["claims"], b["claims"], strict=True):
                self.assertAlmostEqual(x.pop("wording"), y.pop("wording"), places=11)
            for key in ("weighted", "contrast"):
                self.assertAlmostEqual(a["htr"].pop(key), b["htr"].pop(key), places=11)
        self.assertEqual(shown, measured)
