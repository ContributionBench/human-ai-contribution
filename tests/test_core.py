"""Small independent games for the attribution API. No model or study files."""

import itertools
import json
import math
import random
import unittest
from decimal import localcontext
from fractions import Fraction

from contributionbench.core import analyze, plan, validate_schema, validate_value


class PlanningTests(unittest.TestCase):
    def test_order_and_evaluator_cache(self):
        self.assertEqual(plan(3), ["000", "111", "011", "101", "110"])
        self.assertEqual(plan(2, method="exact"), ["00", "11", "01", "10"])
        for method in ("loo", "exact", "sample"):
            seen = []
            response = [0.0]

            def evaluate(mask, seen=seen, response=response):
                seen.append(mask)
                response[0] = 4 - mask.count("1")
                return response

            actual = analyze(["a", "b", "c"], {"u": 1}, evaluate, method=method)
            self.assertEqual(seen, plan(3, method=method))
            self.assertEqual(len(set(seen)), len(seen))
            self.assertEqual(actual["evaluations"], len(seen))
            self.assertEqual(actual["baseline"], [4.0])
            self.assertEqual(actual["full"], [1.0])
            self.assertEqual(actual["weighted"], 0.75)
            self.assertEqual(
                [a["weighted"] for a in actual["attributions"]], [0.25] * 3
            )

    def test_seed_and_sampling(self):
        state = random.getstate()
        options = {"method": "sample", "samples": 4, "seed": 8}
        paths = plan(5, **options)
        self.assertEqual(paths[:2], ["00000", "11111"])
        self.assertEqual(paths, plan(5, **options))
        self.assertNotEqual(paths, plan(5, method="sample", samples=4, seed=9))
        self.assertEqual(state, random.getstate())

    def test_requested_limits(self):
        self.assertEqual(len(plan(9, method="exact")), 512)
        self.assertEqual(len(plan(10, method="exact", max_evals=1024)), 1024)
        for n in (0, -1, 1.0, True, 129, 10**8):
            with self.assertRaises(ValueError):
                plan(n)
        for options in (
            {"method": "loo", "max_evals": 5},
            {"method": "exact", "max_evals": 15},
            {"method": "sample", "max_evals": 4},
            {"max_evals": True},
            {"max_evals": 65537},
            {"seed": 2**63},
            {"seed": "0"},
            {"seed": False},
            {"method": "other"},
            {"samples": 0},
            {"unit_count": 0},
            {"unit_count": True},
            {"unit_count": 4097},
            {"unit_count": 4096, "method": "sample", "samples": 2000},
            {"samples": True},
            {"samples": 1.5},
            {"method": "sample", "samples": 10**20},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                plan(4, **options)

    def test_preflight_before_evaluation(self):
        def forbidden(_):
            self.fail("invalid plans must fail before the first callback")

        with self.assertRaises(ValueError):
            analyze(["x"], {"u": 1}, forbidden, mode="probability")
        with self.assertRaises(ValueError):
            analyze(["x", "y"], {"u": 1}, forbidden, max_evals=2)
        with self.assertRaises(ValueError):
            analyze(
                [str(i) for i in range(10)],
                {str(i): 1 for i in range(1025)},
                forbidden,
                method="exact",
                max_evals=1024,
            )
        with self.assertRaises(ValueError):
            analyze(
                ["x", "y"],
                {str(i): 1 for i in range(4096)},
                forbidden,
                method="sample",
                samples=3000,
            )


class ScoresTests(unittest.TestCase):
    def test_loss_singleton_and_exact_schema(self):
        data = {"0": [2, 8, 20], "1": [4, 4, 10]}
        for method in ("loo", "sample", "exact"):
            value = analyze(
                ["a"], {"u": 2, "v": 1, "tag": 0}, data.__getitem__, method=method
            )
            expected = {
                "mode": "loss",
                "method": method,
                "fields": ["a"],
                "units": ["u", "v", "tag"],
                "weights": [2, 1, 0],
                "evaluations": 2,
                "baseline": data["0"],
                "full": data["1"],
                "gains": [-1, 0.5, 0.5],
                "coverage": 1,
                "weighted": -0.5,
                "pooled": 0.4,
                "attributions": [
                    {
                        "field": "a",
                        "weighted": -0.5,
                        "pooled": 0.4,
                        "units": [-1, 0.5, 0.5],
                    }
                ],
            }
            if method == "sample":
                expected.update(
                    method="exact", requested_method="sample", samples=128, seed=42
                )
            self.assertEqual(json.loads(json.dumps(value, allow_nan=False)), expected)

    def test_screening_and_renormalization(self):
        data = {"0": [1, 1e-8, 0], "1": [0.5, 1, 2]}
        for w, expected in ((0.01, 0.5), (0.02, None)):
            value = analyze(["a"], {"u": 1 - w, "v": w, "tag": 0}, data.__getitem__)
            self.assertEqual(value["coverage"], 1 - w)
            self.assertEqual(value["gains"], [0.5, None, None])
            self.assertEqual(value["weighted"], expected)
            self.assertAlmostEqual(value["pooled"], 1 - 3.5 / (1 + 1e-8))
            row = value["attributions"][0]
            self.assertEqual(row["units"], value["gains"])
            self.assertEqual(row["weighted"], expected)

    def test_no_stable_units(self):
        for baseline in (0, 1e-12):
            for method in ("loo", "exact", "sample"):
                value = analyze(
                    ["a", "b"],
                    {"u": 1},
                    lambda m, baseline=baseline: [baseline],
                    method=method,
                )
                self.assertEqual(value["coverage"], 0)
                self.assertIsNone(value["weighted"])
                self.assertEqual(value["pooled"], None if baseline == 0 else 0)
                for row in value["attributions"]:
                    self.assertEqual(row["units"], [None])
                    self.assertEqual(row["pooled"], value["pooled"])
                    self.assertIsNone(row["weighted"])

    def test_utility_weights_and_ties(self):
        table = {"0": [False, True, 0.5], "1": [True, False, 0.5]}
        out = analyze(["f"], {"u": 3, "v": 1, "tag": 0}, table.get, mode="utility")
        self.assertEqual(out["weighted"], 0.5)
        self.assertEqual(out["pooled"], 0.0)
        self.assertEqual(out["coverage"], 1.0)
        self.assertEqual(out["gains"], [1.0, -1.0, 0.0])

    def test_scale_overflow_and_cancellation(self):
        with localcontext() as context:
            context.prec = 2
            out = analyze(
                ["f"],
                {"u": 1.6e308, "v": 1.6e308},
                lambda m: [1.6e308 if m == "0" else 8e307] * 2,
            )
            self.assertEqual(out["weighted"], 0.5)
            self.assertEqual(out["pooled"], 0.5)
            self.assertEqual(context.prec, 2)
        out = analyze(["f"], {"u": 1}, lambda m: [1e-7 if m == "0" else 1e308])
        self.assertIsNone(out["weighted"])
        self.assertIsNone(out["pooled"])
        self.assertEqual(out["gains"], [None])
        json.dumps(out, allow_nan=False)
        data = {"0": [1e308, 1, 0], "1": [0, 0, 1e308]}
        out = analyze(["f"], {"u": 1, "v": 1, "w": 0}, data.get)
        self.assertEqual(out["pooled"], 1e-308)


class AttributionTests(unittest.TestCase):
    def test_joint_requirement_and_substitutes(self):
        for rule, expected in ((all, 1.0), (any, 0.0)):

            def score(mask, rule=rule):
                return [rule(bit == "1" for bit in mask)]

            for method in ("loo", "exact"):
                out = analyze(
                    ["a", "b"], {"u": 1}, score, mode="utility", method=method
                )
                self.assertEqual(out["weighted"], 1)
                effects = [a["weighted"] for a in out["attributions"]]
                self.assertEqual(effects, [expected if method == "loo" else 0.5] * 2)

    def test_shapley_against_explicit_permutations(self):
        # One adverse interaction, a shared benefit and an irrelevant field.
        def losses(mask):
            a, b, c, _ = map(int, mask)
            return [8 + 2 * a - 3 * b * c, 12 - 6 * a * b + 3 * c, 10 - 9 * c]

        for method in ("exact", "sample"):
            rng = random.Random(73)
            paths = list(itertools.permutations(range(4)))
            if method == "sample":
                paths = [list(range(4)) for _ in range(5)]
                for order in paths:
                    rng.shuffle(order)
            weights = [3, 2, 0]
            expected = [[Fraction(0)] * 5 for _ in range(4)]
            base = losses("0000")
            for order in paths:
                mask = ["0"] * 4
                before = base
                for i in order:
                    mask[i] = "1"
                    after = losses(mask)
                    gains = [Fraction(x - y, b) for x, y, b in zip(before, after, base)]
                    weighted = sum(w * g for w, g in zip(weights, gains)) / sum(weights)
                    pooled = Fraction(sum(before) - sum(after), sum(base))
                    for j, effect in enumerate([*gains, weighted, pooled]):
                        expected[i][j] += effect / len(paths)
                    before = after

            out = analyze(
                list("abcd"),
                dict(zip("uvw", weights)),
                losses,
                method=method,
                seed=73,
                samples=5,
            )
            for row, target in zip(out["attributions"], expected, strict=True):
                actual = [*row["units"], row["weighted"], row["pooled"]]
                for x, y in zip(actual, target, strict=True):
                    self.assertAlmostEqual(x, float(y), places=14)
            for key in ("weighted", "pooled"):
                self.assertAlmostEqual(
                    sum(a[key] for a in out["attributions"]), out[key]
                )


class ValidationTests(unittest.TestCase):
    def test_schema(self):
        for fields in (["x", "x"], [], ["a b"], [None], ["x" * 65], ["-x"], "x"):
            with self.assertRaises(ValueError):
                validate_schema(fields, {"a": 1})
        for units in (
            None,
            {},
            {"": 1},
            {"a": 0},
            {"a": -1},
            {"a": "1"},
            {"a": True},
            {"a": 10**999},
            {"a": math.inf},
            {"a": math.nan},
        ):
            with self.assertRaises(ValueError):
                validate_schema(["a"], units)

    def test_single_value(self):
        self.assertEqual(validate_value(True, utility=True), 1.0)
        self.assertEqual(validate_value(2, utility=False), 2.0)
        with self.assertRaises(ValueError):
            validate_value(True, utility=False)
        with self.assertRaises(ValueError):
            validate_value(2, utility=True)

    def test_callback_contract(self):
        for mode in ("loss", "utility"):
            for bad in (
                None,
                "1",
                b"1",
                1,
                [],
                [1, 2],
                ["1"],
                [None],
                [-1],
                [math.inf],
                [math.nan],
                [10**999],
                [True] if mode == "loss" else [1.001],
            ):
                with self.subTest(mode=mode, bad=bad), self.assertRaises(ValueError):
                    analyze(["a"], {"u": 1}, lambda m, bad=bad: bad, mode=mode)


if __name__ == "__main__":
    unittest.main()
