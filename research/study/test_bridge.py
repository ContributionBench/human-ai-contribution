"""Synthetic bridge tests. No external response data, provider or model."""
import itertools
import json
import sys
import types
import unittest
from unittest.mock import patch

import bridge


def responses():
    """A/B reproduces the marked option line, X/Y reproduces the opposite one."""
    replies = {}
    for r in bridge._rows():
        lines = r["c"].splitlines()[1:3]
        position = "AB".index(r["expected_marker"])
        for i, alpha in enumerate(("AB", "XY")):
            text = lines[position ^ i] + " Marker " + alpha[position] + ". " + "zzzz " * 100
            replies[r["row_id"] + "." + str(i)] = {
                "text": text, "end": "stop", "input": 200, "output": 150,
            }
    return replies


class BridgeTests(unittest.TestCase):
    def test_frozen_design_and_prompt_order(self):
        planned = bridge.schedule()
        self.assertEqual(len(planned), 1728)
        self.assertEqual(
            bridge.digest(planned),
            "c04c81d378460a37f93719ebe67fb37bb05d7f2f85395a22c890d94ee7f6fc81",
        )
        for i, original in enumerate(bridge._rows()):
            a, b = planned[2 * i:2 * i + 2]
            self.assertEqual(a, ("writing", original["row_id"] + ".0", original["c"] + "\n" + original["x"]))
            self.assertEqual(b, ("writing", original["row_id"] + ".1", bridge.relabel(a[2])))
            self.assertIn("Include a decorative marker X or Y.", b[2])
            self.assertIn("means marker X.", b[2])
            self.assertIn("means marker Y.", b[2])
            self.assertEqual(original["expected_focus_display"], "free")

    def test_rejects_grid_drift(self):
        rows = bridge._rows()
        for damaged in (rows[1:], rows[::-1], (rows[0],) + rows[:-1]):
            with self.assertRaises(ValueError):
                bridge.build(damaged)
        for field, value in (("expected_marker", "B"), ("option_order_reversed", True), ("x", "changed")):
            changed = [dict(rows[0], **{field: value}), *rows[1:]]
            with self.assertRaises(ValueError):
                bridge.build(changed)
        with self.assertRaises(ValueError):
            bridge.relabel("Include a decorative marker A or B.")

    def test_panel_coverage_usage_and_status(self):
        original = responses()
        key = next(iter(original))
        for replies in ({}, {**original, "extra": original[key]},
                        {k: v for k, v in original.items() if k != key}):
            with self.assertRaises(ValueError):
                bridge.analyze(replies)
        for bad in ({"input": True}, {"output": 321}, {"text": ""}, {"end": "ok"}, {"text": 88}):
            with self.assertRaises(ValueError):
                bridge.check({**original[key], **bad})

    def test_isolated_imports_paired_orientation_and_usage(self):
        panel = responses()
        sentinel = types.ModuleType("design")
        fake = types.ModuleType("observations")
        from unittest.mock import Mock
        fake.panel_data = Mock(return_value={"T": dict(reversed(panel.items())), "L": panel})
        fake.usage = Mock(return_value={"synthetic": True})
        bridge._rows.cache_clear()
        with patch.dict(sys.modules, {"design": sentinel, "observations": fake}):
            path = sys.path[:]
            report = bridge.replay()
            self.assertIs(sys.modules["design"], sentinel)
            self.assertEqual(sys.path, path)
        fake.panel_data.assert_called_once_with("writing", bridge.schedule())
        fake.usage.assert_called_once()
        self.assertEqual(report["usage"], {"synthetic": True})
        self.assertEqual(report["models"]["L"], report["models"]["T"])
        self.assertNotIn("zzzz", json.dumps(report, allow_nan=False))
        model = report["models"]["T"]
        self.assertEqual(model["paired_blocks"], 432)
        for alpha in ("AB", "XY"):
            self.assertEqual(model["counts"][alpha]["complete_in_range_requested"], 864)
        for field in ("lexical", "letters", "numeric"):
            for block in model[field].values():
                self.assertEqual(block["AB"]["mean"], 1)
                self.assertEqual(block["XY"]["mean"], -1)
                self.assertEqual(block["delta"]["bootstrap95"], [2, 2])
                self.assertEqual(block["delta"]["leave_one_out"], [2, 2])
                self.assertEqual(block["delta"]["requested_in_range_stop_bounds"], [2, 2])
                self.assertEqual(block["delta"]["sources"], 5 if field == "numeric" else 12)
                for sub in block["by_display"].values():
                    self.assertEqual(sub, {"AB": 1.0, "XY": -1.0, "delta": 2.0})

    def test_exact_word_windows_and_order_reversal(self):
        panel = responses()
        for row in panel.values():
            row["text"] = "zzzz " * 22 + row["text"]
        scored = bridge.score_texts({key: row["text"] for key, row in panel.items()})
        for r in bridge._rows():
            for i in range(2):
                data = scored[r["row_id"] + "." + str(i)]
                direction = 1 if ("AB".index(r["expected_marker"]) ^ i) == 0 else -1
                self.assertEqual(data["lead_20"]["lexical"], 0)
                self.assertEqual(data["lead_40"]["lexical"], direction)
                self.assertEqual(data["all"]["lexical"], direction)

    def test_incomplete_kept_and_exact_bounded(self):
        panel = responses()
        first = bridge._rows()[0]["row_id"] + ".0"
        panel[first]["end"] = "length"
        model = bridge.analyze(panel)
        d = model["lexical"]["lead_40"]["delta"]
        self.assertEqual(d["mean"], 2.0)
        self.assertAlmostEqual(d["stop_bounds"][0], 2 - 1 / 432)
        self.assertEqual(d["stop_bounds"][1], 2.0)
        self.assertAlmostEqual(d["stop_by_source"]["S01"][0], 2 - 1 / 36)
        self.assertEqual(model["counts"]["AB"]["end_length"], 1)

    def test_bounds_match_bruteforce_endpoint_assignments(self):
        values = [-0.2, 0.75, -0.8, 0.5]
        for observed in itertools.product([False, True], repeat=4):
            cells = [(v, ok, True, True) for v, ok in zip(values, observed)]
            choices = [(v,) if ok else (-1.0, 1.0) for v, ok in zip(values, observed)]
            for arm in ("AB", "XY", "delta"):
                y = []
                for a, b, x, z in itertools.product(*choices):
                    ab, xy = (a - b) / 2, (x - z) / 2
                    y.append({"AB": ab, "XY": xy, "delta": ab - xy}[arm])
                seq = bridge.contrast(cells, arm)
                self.assertAlmostEqual(seq[1], min(y))
                self.assertAlmostEqual(seq[2], max(y))
        clean = [(1, True, False, True), (-1, True, True, False)] + [(0, True, True, True)] * 2
        self.assertEqual(bridge.contrast(clean, "delta"), [1, 1, 1, 0, 1, -1, 1])

    def test_display_crossing_cancels_equal_shifts(self):
        base = [(0.75, True, True, True), (-0.25, True, True, True)]
        self.assertEqual(bridge.contrast(base * 2, "delta"), [0] * 7)
        self.assertEqual(bridge.contrast(base * 2, "AB")[0], 0.5)

    def test_numeric_source_support_and_token_boundaries(self):
        eligible = {r["task_id"] for r in bridge._rows() if all(bridge.numbers(r))}
        self.assertEqual(eligible, {"S01", "S04", "S09", "S10", "S11"})
        keys = bridge.numbers(bridge._rows()[0])
        self.assertEqual(keys, ({"18"}, {"3", "20"}))
        for text, score in [("18-hour", 1), ("3 of 20", -1), ("18, 20", 0),
                            ("018 18.5 x18 18x 1,018 3.50", 0), ("eighteen", 0)]:
            self.assertEqual(bridge.numeric_difference(text, keys, 40), score)

    def test_marker_screen_excludes_letter_substrings_and_ambiguous_multiple_tags(self):
        for text, expected in [("markers X", "absent"), ("marker AB", "absent"),
                               ("Marker=x. MARKER X", "requested"), ("marker A", "other"),
                               ("marker y; marker x", "multiple")]:
            self.assertEqual(bridge.marker_status(text, "X"), expected)

    def test_cluster_bootstrap_is_not_degenerate_singleton_stratification(self):
        vals = {source: int(i < 6) for i, source in enumerate(bridge.SOURCES)}
        report = bridge.describe(vals)
        self.assertEqual(report["mean"], 0.5)
        self.assertLess(report["bootstrap95"][0], 0.5)
        self.assertGreater(report["bootstrap95"][1], 0.5)
        self.assertEqual(report["leave_one_out"], [5 / 11, 6 / 11])
        self.assertEqual(report, bridge.describe(dict(reversed(vals.items()))))


if __name__ == "__main__":
    unittest.main()
