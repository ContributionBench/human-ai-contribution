"""Analytic ridge checks and synthetic cross-family transfer tests."""

import copy
import json
import math
from unittest import TestCase, main

import design
import transfer as tr
import value


def fixture(signal="unit", n=1):
    cases = []
    records = []
    first = {}
    for family in design.FAMILIES:
        for k in range(n):
            cid = f"{family}-{k:02d}"
            cases.append(
                {
                    "id": cid,
                    "family": family,
                    "parts": [{"truth": t} for t in (1, 0, 1)],
                }
            )
            labels = {}
            loss = {}
            for a in value.ARMS:
                bits = list(map(int, a))
                if signal == "unit":
                    # Sibling parity is orthogonal to the design controls.
                    # The receipt cancels the total loss reduction.
                    y = tuple(bits[(i + 1) % 3] ^ bits[(i + 2) % 3] for i in range(3))
                    loss[a] = [8 - 4 * t for t in y] + [8 + 4 * sum(y)]
                else:
                    # Overall parity is encoded only by the receipt.
                    y = (sum(bits) % 2,) * 3
                    loss[a] = [8, 8, 8, 8 - 4 * y[0]]
                labels[a] = y
            records.append({"id": cid, "unit_losses": loss})
            first[cid] = {
                w: {a: tuple(t ^ int(w in "LS") for t in y) for a, y in labels.items()}
                for w in value.WRITERS
            }
    return cases, records, first, copy.deepcopy(first)


def invert(row):
    for answers in row.values():
        for a, bits in answers.items():
            answers[a] = tuple(1 - x for x in bits)


class Solver(TestCase):
    def test_penalty_scaling_and_clipping(self):
        x = [(0,), (0,), (2,), (2,)]
        y = [0, 0, 1, 1]
        model = tr.Ridge(x).fit(y, (0,))
        self.assertEqual(model.intercept, 0.5)
        self.assertEqual(model.means, (1.0,))
        self.assertEqual(model.scales, (1.0,))
        self.assertAlmostEqual(model.slopes[0], 0.5 / 1.05)
        self.assertAlmostEqual(model.predict([2]), 0.5 + 0.5 / 1.05)
        self.assertEqual(model.predict([-10]), 0)
        self.assertEqual(model.predict([10]), 1)
        repeated = tr.Ridge(x * 7).fit(y * 7, (0,))
        self.assertEqual(model, repeated)

    def test_constant_features_collinearity_and_intercept(self):
        x = [(0, 10, 1), (1, 30, 1)] * 3
        y = [0, 1] * 3
        reg = tr.Ridge(x)
        model = reg.fit(y, (0, 1, 2))
        self.assertEqual(model.scales, (0.5, 10.0, 0.0))
        self.assertAlmostEqual(model.slopes[0], 0.5 / 2.05)
        self.assertAlmostEqual(model.slopes[1], 0.5 / 2.05)
        self.assertEqual(model.slopes[2], 0)
        self.assertEqual(model.predict([1, 10, 123]), model.predict([1, 10, 1]))
        constant = reg.fit([1] * 6, (0, 1, 2))
        self.assertEqual(constant.intercept, 1)
        self.assertEqual(constant.slopes, (0, 0, 0))
        self.assertEqual(constant.predict([100, -800, 7]), 1)

    def test_nonorthogonal_ridge_normal_equations(self):
        x = [(0, 1), (0, 2), (1, 1), (1, 7), (1, 9), (0, 6)]
        y = [1, 0, 0, 1, 1, 0]
        model = tr.Ridge(x).fit(y, (0, 1))
        z = [
            [
                (a - m) / s
                for a, m, s in zip(row, model.means, model.scales, strict=True)
            ]
            for row in x
        ]
        residual = [
            actual
            - model.intercept
            - sum(a * b for a, b in zip(row, model.slopes, strict=True))
            for actual, row in zip(y, z, strict=True)
        ]
        self.assertAlmostEqual(sum(residual), 0)
        for j, b in enumerate(model.slopes):
            self.assertAlmostEqual(
                sum(r * v[j] for r, v in zip(residual, z, strict=True)) / 6, 0.05 * b
            )


class Transfer(TestCase):
    def test_feature_content(self):
        cases, records, _, _ = fixture()
        x = tr.features(cases[0], records[0])
        self.assertEqual(len(x), 48)
        self.assertEqual(x["1011", 0], (1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0.5))
        self.assertEqual(x["1011", 1], (0, 1, 0, 1, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0))
        cases, records, _, _ = fixture("raw")
        r = tr.features(cases[0], records[0])
        self.assertEqual(r["1011", 0][-2:], (0.125, 0))
        self.assertEqual(tuple(map(len, tr.COLUMNS.values())), (13, 14, 14, 15))

    def test_unit_only_and_opposing_writers(self):
        out = tr.compare(*fixture(n=2))
        json.dumps(out, allow_nan=False)
        expected = (0.5 - 0.5 / 1.05) ** 2
        for d in [
            out["overall"],
            *out["by_family"].values(),
            *out["by_writer"].values(),
        ]:
            for m in ("design", "design_raw"):
                self.assertAlmostEqual(d["brier"][m], 0.25)
                self.assertEqual(d["primary"][m], 0.5)
            for m in ("design_unit", "design_both"):
                self.assertAlmostEqual(d["brier"][m], expected)
                self.assertEqual(d["primary"][m], 1)
            g = d["gains"]["design_both_over_design_raw"]
            self.assertAlmostEqual(g["brier_reduction"], 0.25 - expected)
            self.assertEqual(g["primary_increase"], 0.5)
            self.assertEqual(d["primary"]["solver"], 0.5)
            self.assertEqual(d["target_tie_fraction"], 0)
        self.assertEqual(out["overall"]["fields"], 8 * 4 * 48)
        self.assertEqual(out["overall"]["comparisons"], 8 * 4 * 144)
        for fold in out["folds"].values():
            self.assertEqual(fold["training_fields_per_writer"], 6 * 48)
            self.assertEqual(fold["test_fields_per_writer"], 2 * 48)

    def test_only_pooled_likelihood_contains_signal(self):
        d = tr.compare(*fixture("raw"))["overall"]
        self.assertEqual(d["target_tie_fraction"], 0.5)
        for m in ("design", "design_unit"):
            self.assertAlmostEqual(d["brier"][m], 0.25)
            self.assertEqual(d["primary"][m], 0.5)
        for m in ("design_raw", "design_both"):
            self.assertAlmostEqual(d["brier"][m], (0.5 - 0.5 / 1.05) ** 2)
            self.assertEqual(d["primary"][m], 0.75)
        self.assertEqual(
            d["gains"]["design_both_over_design_raw"]["primary_increase"], 0
        )

    def test_exclusion_by_family_and_draw(self):
        cases, records, first, second = fixture(n=2)
        test = design.FAMILIES[-1]
        d = tr.compare(cases, records, first, second)["by_family"][test]
        for case in cases:
            cid = case["id"]
            if case["family"] == test:
                invert(first[cid])
            else:
                invert(second[cid])
        after = tr.compare(cases, records, first, second)["by_family"][test]
        self.assertEqual(after, d)
        for row in second.values():
            invert(row)
        flipped = tr.compare(cases, records, first, second)["by_family"][test]
        self.assertEqual(flipped["primary"]["design_unit"], 0)
        self.assertEqual(flipped["primary"]["design_both"], 0)

    def test_margin_solver_and_double_ties(self):
        target = {a: tuple(map(int, a[:3])) for a in value.ARMS}
        solver = tr.score_case(tr._forecast({}), target)
        self.assertEqual(solver["brier"], 0.125)
        self.assertEqual(solver["primary"], 1)
        weak = {a: tuple(0.5 + 0.01 * t for t in v) for a, v in target.items()}
        tied = tr.score_case(weak, target)
        self.assertEqual(tied["prediction_tie_fraction"], 1)
        self.assertEqual(tied["primary"], 0.5)
        flat = dict.fromkeys(value.ARMS, (0, 0, 0))
        self.assertEqual(tr.score_case(weak, flat)["primary"], 0.5)
        self.assertEqual(tr.score_case(target, flat)["primary"], 0.5)

    def test_fail_closed_on_misalignment_or_missing_data(self):
        cases, records, first, second = fixture()
        with self.assertRaises(ValueError):
            tr.compare(cases, records[::-1], first, second)
        with self.assertRaises(ValueError):
            tr.compare(cases[1:], records[1:], first, second)
        broken = copy.deepcopy(first)
        del broken[cases[0]["id"]]["M"]["0010"]
        with self.assertRaises(ValueError):
            tr.compare(cases, records, broken, second)
        for bad in (0, math.nan, math.inf):
            records[0]["unit_losses"]["0000"][0] = bad
            with self.assertRaises(ValueError):
                tr.compare(cases, records, first, second)


if __name__ == "__main__":
    main()
