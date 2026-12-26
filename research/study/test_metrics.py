"""Offline controls for the fixed-answer predictors. No model dependencies."""

import math
from fractions import Fraction as F
from itertools import permutations, product
from random import Random
from statistics import fmean
from unittest import TestCase, main

import metrics as m
import unit_archive as archive

ROLES = tuple(permutations((3, 2, 1)))
REVEALS = tuple("".join(t) for t in product("01", repeat=3))


def reference_scores(b, c, grades):
    """Calculate the ten fixed-output scores independently with rational arithmetic.

    Decimal strings give exact intended budgets at the 99 percent boundary.
    At these grade levels each positive semantic weight exceeds the entire
    allowed loss of coverage, so every selected unit must be stable for A.
    """
    full = (1, 1, 1, 1)
    decisions = (1, 1, 1, 0)
    graded = (*grades, 0)
    binary = tuple(int(x >= 2) for x in graded)
    masked = tuple(x if x >= 2 else 0 for x in graded)

    def pooled(w, *, screen=True):
        active = [i for i, weight in enumerate(w) if weight]
        if not all(math.isfinite(b[i]) for i in active):
            return None
        if any(not math.isfinite(c[i]) and (not screen or b[i] > 0) for i in active):
            return None
        total = sum(w[i] * F(str(b[i])) for i in active)
        kept = [i for i in active if not screen or b[i] > 1e-8]
        subtotal = sum(w[i] * F(str(b[i])) for i in kept)
        if not subtotal or 100 * subtotal < 99 * total:
            return None
        return float(1 - sum(w[i] * F(str(c[i])) for i in kept) / subtotal)

    def semantic(w):
        gain = F(0)
        for i, weight in enumerate(w):
            if weight:
                if not (math.isfinite(b[i]) and b[i] > 1e-8 and math.isfinite(c[i])):
                    return None
                gain += weight * (1 - F(str(c[i])) / F(str(b[i])))
        return float(gain / sum(w))

    return {
        "raw_full": pooled(full, screen=False),
        "raw_common": pooled(full),
        "masked_raw": pooled(binary),
        "uniform_semantic": semantic(full),
        "binary_htr": semantic(binary),
        "graded_htr": semantic(graded),
        "graded_information": pooled(graded),
        "graded_on_binary_support": semantic(masked),
        "positive_support_raw": pooled(decisions),
        "positive_support_equal": semantic(decisions),
    }


class FormulaEquivalence(TestCase):
    def compare(self, b, c, w):
        actual = m.predict(b, c, w, "010")
        self.assertEqual(m.EPSILON, 1e-8)
        self.assertEqual(m.MIN_COVERAGE, 0.99)
        expected = reference_scores(b, c, w)
        for key, value in expected.items():
            if value is None:
                self.assertIsNone(actual[key], key)
            else:
                self.assertTrue(
                    math.isclose(value, actual[key], abs_tol=1e-13, rel_tol=1e-13),
                    (key, value, actual[key], b, c, w),
                )

    def test_all_orders_and_budget_boundaries(self):
        for w in ROLES:
            for position in range(4):
                for low in (
                    0,
                    1e-10,
                    1e-8,
                    math.nextafter(1e-8, math.inf),
                    1e-6,
                    math.inf,
                    math.nan,
                ):
                    b = [1.0, 2.0, 3.0, 4.0]
                    c = [0.2, 3.1, 0.1, 9.0]
                    b[position] = low
                    self.compare(b, c, w)
                    c[position] = math.nan
                    self.compare(b, c, w)
            for small in (0.9e-8, 1e-8):
                for stable in (8e-7, 9.9e-7, 1e-6):
                    self.compare([small, stable, 0, 0], [0.1, 0.2, 0.3, 0.4], w)
            self.compare([0] * 4, [1] * 4, w)
            self.compare([1.4e308] * 4, [7e307] * 4, w)

    def test_random_direct_parity(self):
        rng = Random(12262026)
        for w in ROLES:
            for _ in range(40):
                self.compare(
                    [10 ** rng.uniform(-11, 2) for _ in range(4)],
                    [rng.random() * 20 for _ in range(4)],
                    w,
                )

    def test_token_sums_are_unit_inputs(self):
        b = [3, 1, 2, 6, 4, 2, 19, 42]
        c = [4, 1, 7, 2, 4, 3, 1, 2]
        owners = [0, 0, 1, 1, 1, 2, 3, 3]
        B, C = (archive.aggregate(x, owners, 4) for x in (b, c))
        self.assertEqual(B, [4, 12, 2, 61])
        self.assertEqual(C, [5, 13, 3, 3])
        self.assertAlmostEqual(
            m.predict(B, C, (3, 2, 1), "101")["raw_full"],
            1 - sum(c) / sum(b),
        )


class Predictors(TestCase):
    def test_full_factorial_closed_forms(self):
        b = [2, 5, 3, 11]
        for w, mask in product(ROLES, REVEALS):
            for on in (0, 1):
                c = [b[i] - 1 if bit == "1" else b[i] for i, bit in enumerate(mask)]
                c.append(1 if on else 11)
                result = m.predict(b, c, w, mask)
                self.assertEqual(tuple(result), m.METHODS)
                self.assertTrue(
                    all(type(x) is float and math.isfinite(x) for x in result.values())
                )
                diff = [1 - F(x, y) for x, y in zip(c, b, strict=True)]
                keep = [i for i in range(3) if w[i] >= 2]
                expected = {
                    "raw_full": 1 - F(sum(c), sum(b)),
                    "uniform_semantic": sum(diff) / 4,
                    "positive_support_raw": 1 - F(sum(c[:3]), sum(b[:3])),
                    "positive_support_equal": sum(diff[:3]) / 3,
                    "masked_raw": 1
                    - F(sum(c[i] for i in keep), sum(b[i] for i in keep)),
                    "binary_htr": sum(diff[i] for i in keep) / 2,
                    "graded_htr": sum(w[i] * diff[i] for i in range(3)) / 6,
                    "graded_information": 1
                    - F(
                        sum(w[i] * c[i] for i in range(3)),
                        sum(w[i] * b[i] for i in range(3)),
                    ),
                    "graded_on_binary_support": sum(w[i] * diff[i] for i in keep) / 5,
                    "solver_prior": F(sum(w[i] * int(mask[i]) for i in range(3)), 12),
                    "count": mask.count("1"),
                    "tie": 0,
                    "graded_probability": sum(
                        w[i] * (math.exp(-c[i]) - math.exp(-b[i])) for i in range(3)
                    )
                    / 6,
                    "solver_headroom": sum(
                        w[i] * (1 - math.exp(-b[i])) * int(mask[i]) for i in range(3)
                    )
                    / 6,
                }
                expected["raw_common"] = expected["raw_full"]
                for method, v in expected.items():
                    self.assertAlmostEqual(result[method], float(v), msg=method)

    def test_no_clipping_and_no_effect(self):
        b = [1, 1, 1, 1]
        null = m.predict(b, b, (1, 2, 3), "000")
        self.assertTrue(all(v == 0 for v in null.values()))
        bad = m.predict(b, [4] * 4, (1, 2, 3), "000")
        self.assertEqual(bad["raw_full"], -3)
        self.assertAlmostEqual(bad["graded_htr"], -3)
        self.assertLess(bad["graded_probability"], 0)

    def test_receipt_leakage_and_low_grade_omission(self):
        b = [1.0, 2.0, 4.0, 10.0]
        w = (3, 2, 1)
        tag = m.predict(b, [1, 2, 4, 1], w, "000")
        only_low = m.predict(b, [1, 2, 2, 10], w, "001")
        only_high = m.predict(b, [0.7, 2, 4, 10], w, "100")
        self.assertGreater(tag["raw_full"], only_low["raw_full"])
        self.assertGreater(tag["uniform_semantic"], 0)
        for name in ("masked_raw", "binary_htr", "graded_on_binary_support"):
            self.assertEqual(only_low[name], 0)
        for name in set(m.METHODS) - {"raw_full", "raw_common", "uniform_semantic"}:
            self.assertEqual(tag[name], 0)
        self.assertGreater(only_high["graded_htr"], only_low["graded_htr"])
        for name in (
            "positive_support_equal",
            "positive_support_raw",
            "graded_information",
        ):
            self.assertLess(only_high[name], only_low[name])

    def test_permutation_identities(self):
        b = [2, 0.6, 1.5, 20]
        c = [0.4, 1, 1.2, 10]
        for mask in REVEALS:
            values = [m.predict(b, c, w, mask) for w in ROLES]
            for key in ("graded_htr", "binary_htr", "graded_on_binary_support"):
                self.assertAlmostEqual(
                    fmean(r[key] for r in values), values[0]["positive_support_equal"]
                )
            self.assertAlmostEqual(
                fmean(r["solver_prior"] for r in values), mask.count("1") / 6
            )
        self.assertEqual(
            m.predict(b, c, (3, 2, 1), "100")["solver_prior"],
            m.predict(b, c, (3, 2, 1), "011")["solver_prior"],
        )

    def test_probability_support(self):
        tiny = m.predict([1e-20, 0, 0, 1], [0, 0, 0, 1], (3, 2, 1), "100")
        self.assertEqual(tiny["solver_headroom"], 5e-21)
        self.assertEqual(tiny["graded_probability"], 5e-21)
        self.assertIsNone(tiny["graded_htr"])
        missing = m.predict([1, 2, math.inf, 1], [1, 1, 1, 1], (3, 2, 1), "010")
        self.assertIsNone(missing["graded_probability"])
        self.assertIsNone(missing["graded_htr"])
        self.assertIsNotNone(missing["binary_htr"])
        self.assertIsNotNone(missing["solver_headroom"])
        self.assertIsNone(
            m.predict([1, 2, math.inf, 1], [1, 1, 1, 1], (3, 2, 1), "001")[
                "solver_headroom"
            ]
        )

    def test_bad_inputs(self):
        default = ([1] * 4, [1] * 4, (3, 2, 1), "001")
        for i, options in enumerate(
            (
                ([1] * 5, None, [1, 1, True, 1], [-1, 1, 1, 1]),
                ([1] * 3, ["1"] * 4, [1, 1, 1, -math.inf]),
                ((1, 1, 1), (True, 2, 3), (3, 2, 1, 0), (0, 1, 2), None),
                ("0010", "00", "00x", "００１", 1, None),
            )
        ):
            for bad in options:
                values = list(default)
                values[i] = bad
                with self.assertRaises(ValueError):
                    m.predict(*values)


if __name__ == "__main__":
    main(verbosity=2)
