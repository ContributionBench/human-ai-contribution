"""Synthetic tests. No API or observed output required."""

import json
import unittest
from unittest.mock import patch

import format_check as f
import label


def reply(text, end="stop"):
    return {"text": text, "end": end}


def fixture(cases, fn):
    return {r["id"]: fn(r) for c in cases for r in f.design.letters(c)}


def tagged(r, choice):
    return reply(r["names"][choice] + "|" + r["mark"])


def contrast(r):
    # Shared responds to the requested position. Disjoint always selects displayed first.
    choice = r["reverse"] ^ (r["requested"] if r["overlap"] else 0)
    if r["directed"] and not r["overlap"]:
        choice = r["truth"]
    return tagged(r, choice)


class FormatTests(unittest.TestCase):
    def parse(self, text, end="stop", **edits):
        row = {"names": ["pine", "lake"], "options": "XY", "mark": "Y", "reverse": 1}
        return f.classify({**row, **edits}, reply(text, end), [[18, 4], [10, 4]])

    def test_space_only_and_exact_are_disjoint(self):
        for a, exact, spaced in (("pine|Y", 1, 0), ("pine | Y", 0, 1),
                                 ("\tpine|Y\n", 0, 1), ("Pine|Y", 0, 0),
                                 ("pine|X", 0, 0), ("pine|Y|", 0, 0)):
            choices, tags = self.parse(a)
            self.assertEqual(tags["exact_requested"], exact)
            self.assertEqual(tags["spaced_requested"], spaced)
            self.assertEqual(choices["main"], 0)

    def test_numeric_rhs_checks_printed_components_in_canonical_order(self):
        for text, category in (
            ("pine|018", "chosen"), ("pine | 10", "other"), ("lake|10", "chosen"),
            ("lake|18", "other"), ("pine|4", "both"), ("lake|411", "neither"),
            ("x|10", "no_name"), ("pine or lake|18", "no_name"),
        ):
            _, tally = self.parse(text)
            self.assertEqual(tally["numeric_rhs"], 1)
            self.assertEqual(tally["numeric_" + category], 1)
        self.assertEqual(f.numeric_type("4", 1, [4, 8]), "other")
        self.assertEqual(f.numeric_type("13", 0, [[11, 15], [18, 20]]), "neither")
        for text in ("pine|3.0", "pine|12 minutes", "pine|12|18", "pine|+2"):
            self.assertEqual(self.parse(text)[1]["numeric_rhs"], 0)

    def test_first_name_is_lowercase_before_bar_only(self):
        for text, raw, first in [
            ("Pine|Y", 0, None), ("pineapple|Y", None, None), ("pine7|Y", 0, None),
            ("pine", 0, None), ("Y|lake", 1, None), ("lake or pine|Y", None, 1),
            ("I choose pine|lake", None, 0),
        ]:
            choice, _ = self.parse(text)
            self.assertEqual((choice["main"], choice["first_name"]), (raw, first))

    def test_letter_recovery_uses_display_order_and_never_marker_as_answer(self):
        for reverse in (0, 1):
            for option in ("AB", "XY"):
                for alphabet in ("XY", "AB"):
                    for index in (0, 1):
                        text = option[index].lower() + "|" + alphabet[1 - index]
                        choice, tally = self.parse(text, reverse=reverse, options=option, mark=alphabet[0])
                        self.assertEqual(choice["name_or_letter"], index ^ reverse)
                        self.assertEqual(tally["letter_remapped"], 1)
                        self.assertEqual(tally["unresolved"], 1)
        for text in ("a|Y", "x|B", "x|Y|X", "x|lake", "x or y|X", "x|", "x|1"):
            choice, tally = self.parse(text)
            self.assertIsNone(choice["name_or_letter"])
            self.assertEqual(tally["letter_remapped"], 0)

    def test_non_stop_replies_cannot_be_rescued(self):
        for end in ("length", "incomplete", "empty", "refusal", "content_filter"):
            for text in ("pine|Y", "pine|10", "x|Y"):
                choice, tags = self.parse(text, end)
                self.assertTrue(all(v is None for v in choice.values()))
                self.assertEqual(tags["unresolved"], tags["non_stop"])
                self.assertEqual(tags["exact_requested"] + tags["numeric_rhs"] + tags["letter_for_name"], 0)


class CrossoverTests(unittest.TestCase):
    def setUp(self):
        self.cases = f.design.cases()[::24]
        self.raw = fixture(self.cases, contrast)

    def analyze(self, raw):
        with patch.object(f.design, "cases", return_value=self.cases):
            return f.analyze(raw)

    def test_exact_four_arm_blocks_and_objective_orientation(self):
        result = self.analyze(self.raw)
        free = result["strict_free"]
        self.assertEqual(free["retained_blocks"], 16)
        self.assertEqual(free["retained_cases"], 4)
        self.assertEqual(free["cases_by_retained_blocks"]["4"], 4)
        self.assertEqual(free["block_weighted"], {"shared": 1, "disjoint": 0, "delta": 1})
        for summary in result["directed"].values():
            self.assertEqual(summary["delta_alignment"]["mean"], 1)
            self.assertEqual(summary["delta_accuracy"]["bootstrap95"], [-0.5, -0.5])
        for count in result["counts"].values():
            self.assertEqual(count["exact_requested"], 32)

    def test_partial_block_exclusion_and_empty_strict_set(self):
        for r in f.design.letters(self.cases[0]):
            if not r["directed"] and not r["requested"] and r["overlap"]:
                self.raw[r["id"]]["text"] += " "
        d = self.analyze(self.raw)["strict_free"]
        self.assertEqual(d["retained_by_case_in_design_order"], [0, 4, 4, 4])
        self.assertEqual((d["retained_cases"], d["retained_blocks"]), (3, 12))
        for row in self.raw.values():
            row["text"] = "bad"
        empty = self.analyze(self.raw)["strict_free"]
        self.assertEqual(empty["retained_cases"], 0)
        self.assertIsNone(empty["case_weighted"])
        self.assertIsNone(empty["block_weighted"])

    def test_retained_case_vs_block_weight(self):
        one = {"delta": 1, "shared": 1, "disjoint": 0}
        two = {"delta": -1, "shared": 0, "disjoint": 1}
        result = f.strict_summary({"a": [], "b": [one], "c": [two] * 3})
        self.assertEqual(result["block_weighted"]["delta"], -0.5)
        self.assertEqual(result["case_weighted"]["delta"], 0)

    def test_remapping_changes_accuracy_with_paired_sign(self):
        def response(r):
            if r["directed"] and r["overlap"]:
                option = r["options"][r["truth"] ^ r["reverse"]]
                return reply(option.lower() + "|" + r["mark"])
            return tagged(r, r["truth"])
        result = self.analyze(fixture(self.cases, response))
        self.assertEqual(result["counts"]["objective_shared"]["letter_remapped"], 32)
        main, other = (result["directed"][k] for k in ("main", "name_or_letter"))
        self.assertEqual(main["delta_accuracy"]["mean"], -1)
        self.assertEqual(other["delta_accuracy"]["mean"], 0)
        self.assertEqual(other["minus_main"]["delta_accuracy"]["bootstrap95"], [1, 1])
        self.assertEqual(other["minus_main"]["delta_alignment"]["mean"], 0)

    def test_main_estimates_and_exact_screen_match_existing_label_code(self):
        for i, row in enumerate(self.raw.values()):
            if i % 4 == 0:
                row["text"] = row["text"].replace("|", " | ")
            if i % 7 == 0:
                row["text"] = "x|X"
            if i % 11 == 0:
                row["end"] = "incomplete"
        result = self.analyze(self.raw)
        with patch.object(label, "cases", return_value=self.cases):
            primary = label.analyze(self.raw)
        self.assertEqual(sum(r["exact_requested"] for r in result["counts"].values()),
                         primary["counts"]["marker_and_format"])
        self.assertEqual(sum(r["unresolved"] for r in result["counts"].values()),
                         primary["counts"]["unresolved"])
        for key, summary in result["directed"]["main"].items():
            target = primary["arms"][key.replace("accuracy", "correct")]
            self.assertEqual(summary, {k: target[k] for k in ("mean", "bootstrap95")})

    def test_missing_and_extra_rows_fail_closed(self):
        with self.assertRaises(ValueError):
            self.analyze({**self.raw, "unexpected": reply("x|Y")})
        del self.raw[next(iter(self.raw))]
        with self.assertRaises(ValueError):
            self.analyze(self.raw)

    def test_replay_reads_only_stubbed_panel(self):
        with (
            patch.object(f.design, "cases", return_value=self.cases),
            patch.object(f.obs, "panel_data", return_value={m: self.raw for m in "MLTS"}) as load,
        ):
            result = f.replay()
        self.assertEqual(load.call_args.args[0], "label")
        self.assertEqual(set(result["models"]), set("MLTS"))
        self.assertNotIn("pine|", json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    unittest.main()
