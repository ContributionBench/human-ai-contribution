"""Independent checks for target / foil comparisons. No model is required."""

import json
import math
import random
import unittest
from decimal import localcontext

from contributionbench.contrast import contrast_from_losses, contrast_htr
from contributionbench.core import analyze


def pair(a, b, c, d):
    return {"reference": [a, b], "prompt": [c, d]}


def unit(*pairs, name="decision", weight=1):
    return {"id": name, "weight": weight, "pairs": list(pairs)}


def score(a, b, c, d):
    return contrast_from_losses([unit(pair(a, b, c, d))])


class ContrastTests(unittest.TestCase):
    def test_shared_wording_gain_cancels(self):
        result = score(8, 10, 4, 6)
        self.assertEqual(result["weighted"], 0.5)
        self.assertEqual(result["pooled"], 0.5)
        self.assertEqual(result["contrast"], 0)
        self.assertEqual(result["target_component"], -result["foil_component"])
        self.assertGreater(result["target_component"], 0)
        self.assertEqual(result["target_delta_nats"], 4)
        self.assertEqual(result["foil_delta_nats"], 4)
        self.assertIsNone(result["units"][0]["wording_disagreement"])

    def test_improving_target_but_foil_improves_more(self):
        result = score(4, 5, 3, 2)
        self.assertGreater(result["weighted"], 0)
        self.assertLess(result["contrast"], 0)
        self.assertGreater(result["target_component"], 0)
        self.assertLess(result["foil_component"], 0)
        row = result["units"][0]["pairs"][0]
        self.assertEqual(row["target_gain"], 0.25)
        self.assertEqual(row["foil_gain"], 0.6)
        self.assertEqual(row["reference"], [4, 5])
        self.assertEqual(row["prompt"], [3, 2])

    def test_change_driven_only_by_the_foil(self):
        result = score(3, 3, 3, 3 + math.log(3))
        self.assertEqual(result["p_reference"], 0.5)
        self.assertAlmostEqual(result["p_prompt"], 0.75)
        self.assertAlmostEqual(result["contrast"], 0.25)
        self.assertEqual(result["weighted"], 0)
        self.assertEqual(result["target_component"], 0)
        self.assertEqual(result["foil_component"], result["contrast"])

    def test_random_independent_formulas_and_symmetries(self):
        def p(t, f):
            return math.exp(-t) / (math.exp(-t) + math.exp(-f))

        rng = random.Random(415)
        for _ in range(40):
            a, b, c, d = [rng.uniform(1, 15) for _ in range(4)]
            r = score(a, b, c, d)
            actual = p(c, d) - p(a, b)
            target = (p(c, b) - p(a, b) + p(c, d) - p(a, d)) / 2
            self.assertAlmostEqual(r["contrast"], actual)
            self.assertAlmostEqual(r["target_component"], target)
            self.assertAlmostEqual(r["foil_component"], actual - target)
            self.assertAlmostEqual(score(b, a, d, c)["contrast"], -actual)
            self.assertAlmostEqual(score(c, d, a, b)["contrast"], -actual)
            self.assertAlmostEqual(r["weighted"], 1 - c / a)

    def test_renderings_share_one_budget_and_zero_weight_still_pools(self):
        units = [
            unit(pair(4, 4, 2, 4), pair(4, 4, 4, 2), weight=3),
            unit(pair(1, 1, 1, 2), name="amount"),
            unit(pair(40, 60, 0, 60), name="receipt", weight=0),
        ]
        result = contrast_from_losses(units)
        self.assertEqual(result["pair_count"], 4)
        self.assertEqual(result["disagreeing_units"], ["decision"])
        first = result["units"][0]
        self.assertTrue(first["wording_disagreement"])
        self.assertEqual(first["min_contrast"], -first["max_contrast"])
        self.assertEqual(first["contrast"], 0)
        self.assertEqual(first["weighted"], 0.25)
        self.assertAlmostEqual(result["contrast"], score(1, 1, 1, 2)["contrast"] / 4)
        # Flatten the target strings for an independent call to the public API.
        table = {"0": [4, 4, 1, 40], "1": [2, 4, 1, 0]}
        weights = {"a": 1.5, "b": 1.5, "c": 1, "d": 0}
        original = analyze(["x"], weights, table.__getitem__)
        for key in ("weighted", "pooled", "coverage"):
            self.assertEqual(result[key], original[key])
        units[0]["pairs"] *= 2
        repeated = contrast_from_losses(units)
        self.assertEqual(result["contrast"], repeated["contrast"])
        self.assertEqual(result["weighted"], repeated["weighted"])
        self.assertNotEqual(result["pooled"], repeated["pooled"])

    def test_screening_applies_only_to_original_ratio(self):
        for weight in (99, 98):
            result = contrast_from_losses(
                [
                    unit(*([pair(4, 5, 2, 3)] * 7), weight=weight),
                    unit(pair(1e-8, 0, 1, 0), name="rare", weight=100 - weight),
                ]
            )
            self.assertEqual(result["coverage"], weight / 100)
            self.assertEqual(result["weighted"], 0.5 if weight == 99 else None)
            self.assertLess(result["contrast"], 0)
            row = result["units"][1]["pairs"][0]
            self.assertIsNone(row["target_gain"])
            self.assertIsNone(row["foil_gain"])
        zero = score(0, 0, 0, 2)
        self.assertIsNone(zero["weighted"])
        self.assertIsNone(zero["pooled"])
        self.assertGreater(zero["contrast"], 0)

    def test_extreme_finite_values_and_stable_tails(self):
        with localcontext() as ctx:
            ctx.prec = 2
            result = contrast_from_losses(
                [
                    unit(pair(1.7e308, 0, 0, 1.7e308), weight=1.7e308),
                    unit(pair(1.7e308, 0, 0, 1.7e308), name="b", weight=1.7e308),
                ]
            )
            self.assertEqual(ctx.prec, 2)
        for key in ("contrast", "weighted", "pooled", "coverage"):
            self.assertEqual(result[key], 1)
        json.dumps(result, allow_nan=False)
        self.assertIsNone(score(1e-7, 1, 1e308, 1)["weighted"])
        near_one = score(2, 52, 2, 53)
        self.assertEqual(near_one["p_reference"], near_one["p_prompt"])
        expected = math.exp(-50) - math.exp(-51)
        self.assertAlmostEqual(near_one["contrast"] / expected, 1)
        self.assertEqual(near_one["contrast"], -score(52, 2, 53, 2)["contrast"])


class InterfaceTests(unittest.TestCase):
    def test_scorer_isolation_caching_and_replay(self):
        units = [unit(["Private A.", "Private B."], ["Private A.", "Private C."])]
        calls, buffer = [], [0]
        losses = {
            "Private A.": [4, 3],
            "Private B.": [5, 2],
            "Private C.": [5, 7],
        }

        def scorer(prompt, parts):
            self.assertEqual(len(parts), 1)
            text = parts.pop()
            calls.append((prompt, text))
            units.clear()
            buffer[0] = losses[text][int(prompt == "private prompt")]
            return buffer

        measured = contrast_htr("", "private prompt", units, scorer)
        self.assertCountEqual(
            calls, [(p, x) for x in losses for p in ("", "private prompt")]
        )
        replay = contrast_from_losses([unit(pair(4, 5, 3, 2), pair(4, 5, 3, 7))])
        self.assertEqual(measured, replay)
        self.assertNotIn("private", json.dumps(measured).lower())

    def test_invalid_plan_fails_before_any_scoring(self):
        good = unit(["one", "two"])

        def forbidden(*args):
            self.fail("The entire plan must be validated before the first call.")

        for entries in (
            [],
            None,
            [good, good],
            [good, unit(["a", "b"], name="other", weight=-1)],
            [unit()],
            [unit(["a", "b"], name="bad id")],
            [unit(["a", "b"], weight=0)],
            [unit(["a", "b"], weight=True)],
            [unit(["a", "b"], weight=float("inf"))],
            [unit(["a", "b"], weight=10**1000)],
            [unit(["same", "same"])],
            [unit(["a", " "])],
            [unit(["a", "b\x00"])],
            [unit(["a", "\ud800"])],
            [unit(["a", "b", "c"])],
            [unit("ab")],
            [unit(*([["a", "b"]] * 4097))],
            [{**good, "missing": 1}],
        ):
            with self.assertRaises(ValueError):
                contrast_htr("", "prompt", entries, forbidden)
        for ref, prompt in ((" ", "yes"), ("", ""), (None, "text"), ("", "a" * 20001)):
            with self.assertRaises(ValueError):
                contrast_htr(ref, prompt, [good], forbidden)
        forbidden.template = "plain"
        with self.assertRaises(ValueError):
            contrast_htr("", "prompt", [good], forbidden)
        with self.assertRaises(TypeError):
            contrast_htr("", "prompt", [good], None)

    def test_reject_malformed_and_nonfinite_even_when_unweighted(self):
        good = unit(pair(1, 2, 3, 4))
        for bad in (
            None,
            [1, 2],
            {"reference": [1, 2]},
            {"reference": [1, 2], "prompt": "34"},
            {**pair(1, 2, 3, 4), "extra": 0},
            {"reference": [1], "prompt": [3, 4]},
            *(
                pair(1, 2, 3, v)
                for v in (-1, True, None, "4", math.inf, math.nan, 10**1000)
            ),
        ):
            with self.assertRaises(ValueError):
                contrast_from_losses([good, unit(bad, name="bad", weight=0)])

    def test_callback_shape_nonfinite_and_token_drift(self):
        for invalid in ([], 2, "2", [2, 3], [True], [-1], [math.nan]):
            with self.assertRaises(ValueError):
                contrast_htr("", "p", [unit(["a", "b"])], lambda *_, x=invalid: x)

        def scorer(prompt, texts):
            scorer.unit_token_counts = [2 if prompt else 1]
            return [2]

        with self.assertRaisesRegex(ValueError, "token counts changed"):
            contrast_htr("", "p", [unit(["a", "b"])], scorer)


if __name__ == "__main__":
    unittest.main()
