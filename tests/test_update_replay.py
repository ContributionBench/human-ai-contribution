"""End-to-end offline checks on the paired decisions and conversation graphs."""

import hashlib
import unittest
from pathlib import Path
from statistics import fmean

from contributionbench import replay_probe
from examples.updates import calibration, forecast, history, page, replay
from examples.updates.design import FAMILIES, MODELS


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = replay.load("observations.json")
        cls.obs, cls.usage = replay.index(cls.rows)
        cls.expected = replay.load("results.json")

    def test_stored_manifest_and_analysis(self):
        for entry in (replay.ROOT / "SHA256SUMS").read_text().splitlines():
            sha, filename = entry.split("  ")
            self.assertEqual(
                hashlib.sha256((replay.ROOT / filename).read_bytes()).hexdigest(), sha
            )
        self.assertEqual(self.expected["usage"], self.usage)
        summary = replay.results(self.obs, intervals=False)
        for key, value in summary.items():
            self.assertEqual(value, self.expected[key])
        full = summary["overall"]
        self.assertEqual(full["n"], 160)
        self.assertEqual(summary["without_series"]["n"], 140)
        self.assertEqual(
            full["hybrid pair"] - full["review pair"],
            full["hybrid rescues"] - full["hybrid harms"],
        )
        self.assertAlmostEqual(
            self.expected["paired"]["support"][0],
            (full["hybrid pair"] - full["review pair"]) / 160,
        )
        self.assertAlmostEqual(
            self.expected["paired"]["behavior"][0],
            full["review mae"] - full["hybrid mae"],
        )
        self.assertEqual(set(summary["by_family"]), set(FAMILIES))

    def test_no_incomplete_or_duplicate_schedules(self):
        for rows in (
            self.rows[1:],
            self.rows[:-1] + [self.rows[0]],
            [[0, "changed", *self.rows[0][2:]]] + self.rows[1:],
        ):
            with self.assertRaises(ValueError):
                replay.index(rows)

    def test_attempted_forecast_and_probabilities_are_separate(self):
        saved = replay.load("forecasts.json")
        report = forecast.results(self.obs, saved)
        self.assertEqual(report, replay.load("forecast-results.json"))
        for name in ("probe", "review", "hard"):
            self.assertEqual(
                report["mae"]["overall"][name], self.expected["overall"][name + " mae"]
            )
        self.assertAlmostEqual(
            report["mae"]["overall"]["review_and_probe"],
            self.expected["overall"]["hybrid mae"],
        )
        with self.assertRaises(ValueError):
            forecast.data(saved[:-1] + [saved[0]])

    def test_out_of_family_only(self):
        # An unpenalized intercept on just the other group gives its mean.
        a = {"blue": [([1], 0.1), ([1], 0.3)], "gold": [([1], 0.9)]}
        result = calibration.crossfit(a)
        for x in result.values():
            self.assertAlmostEqual(x, 0.7)
        # Alter only a test outcome. Its own prediction remains the same.
        a["gold"][0] = ([1], 0.4)
        self.assertAlmostEqual(calibration.crossfit(a)["gold"], 0.2)
        summary = calibration.results(self.obs)
        self.assertEqual(summary, replay.load("calibration-results.json"))
        for k in calibration.METHODS:
            self.assertAlmostEqual(
                summary["overall"][k],
                fmean(s[k] for s in summary["by_family"].values()),
            )

    def test_standalone_probe(self):
        sample, summary = replay.example(self.obs)
        self.assertEqual(sample, replay.load("probe.json"))
        checked = replay_probe(sample, replay.load("trace.json"))
        self.assertEqual(checked["observations"], summary["observations"])
        self.assertEqual(checked["probe_sha256"], summary["probe_sha256"])
        self.assertIsNotNone(checked["htr"])
        self.assertAlmostEqual(checked["htr"], replay.load("trace.json")["htr"])

    def test_page_data(self):
        self.assertEqual(
            page.build(), Path("docs/decisions.html").read_text(encoding="utf8")
        )
        for c in replay.cases():
            base, *edits = page.make_case(c, self.obs)["records"]
            for record in edits:
                self.assertEqual(base["sources"], record["sources"][:-1])
                self.assertEqual(record["text"], record["sources"][-1])
                for refs in record["citations"]:
                    self.assertTrue(
                        all(1 <= ref <= len(record["sources"]) for ref in refs)
                    )
        self.assertNotIn("</script><img", page.render([{"example": "</script><img"}]))

    def test_history_paths(self):
        rows = replay.load("conversations.json")
        report, fixture = history.evaluate(rows)
        self.assertEqual(len(rows), 192)
        from json import loads

        self.assertEqual(
            fixture,
            loads(Path("contributionbench/fixtures/corrections.json").read_text()),
        )
        for m in MODELS:
            for kind in ("update", "placebo"):
                self.assertEqual(report[m][kind]["n"], 24)
        self.assertTrue(
            all(
                (c["kind"] == "update") == (c["full"] != c["omitted"])
                for c in history.cases()
            )
        )
        for kind in ("update", "placebo"):
            self.assertEqual(
                12,
                sum(c["omitted_first"] for c in history.cases() if c["kind"] == kind),
            )
        rows[0][2][4][0] = "context changed"
        with self.assertRaises(ValueError):
            history.evaluate(rows)
