"""Exhaustive joint checks of the reader registry and the fixed-score identity."""

import json
from collections import Counter
from itertools import permutations, product
from random import Random
from statistics import fmean
from unittest import TestCase, main

import metrics
import roles

ORDER = tuple(permutations((3, 2, 1)))
BITS = tuple(product((0, 1), repeat=3))


def truth(left, right):
    def reward(v, w):
        return sum(weight for ok, weight in zip(v, w, strict=True) if ok)

    return tuple(
        int(reward(left, w) > reward(right, w))
        - int(reward(left, w) < reward(right, w))
        for w in ORDER
    )


def utility(targets, predictions):
    points = 0
    for t, p in zip(targets, predictions, strict=True):
        if not p or not t:
            points += 1
        elif p == t:
            points += 2
    return points / 12


class Registry(TestCase):
    def test_registry_order_and_class_sizes(self):
        self.assertEqual(roles.ROLES, ORDER)
        table = roles.registry()
        self.assertEqual(json.loads(json.dumps(table)), table)
        self.assertEqual(len(table), 64)
        self.assertEqual(
            Counter(r["kind"] for r in table.values()),
            {"identical": 8, "dominance": 38, "swap": 12, "two_vs_one": 6},
        )
        for label, row in table.items():
            left, right = (tuple(map(int, v)) for v in label.split(":"))
            t = truth(left, right)
            self.assertEqual(list(t), row["truth"])
            pairs = row["exchanges"]
            if row["kind"] == "swap":
                self.assertEqual(sorted(i for q in pairs for i in q), list(range(6)))
                fixed = next(i for i in range(3) if left[i] == right[i])
                for w, (i, j) in enumerate(pairs, 1):
                    self.assertEqual((t[i], t[j]), (1, -1))
                    self.assertEqual((ORDER[i][fixed], ORDER[j][fixed]), (w, w))
            else:
                self.assertFalse(pairs)

    def test_all_46656_reader_prediction_vectors(self):
        signs = tuple(product((-1, 0, 1), repeat=6))
        for x, y in product(BITS, repeat=2):
            t = truth(x, y)
            shared = max(utility(t, [v] * 6) for v in (-1, 0, 1))
            separate = max(utility(t, p) for p in signs)
            # Even a single transitive ranking by unweighted correctness
            # attains the per-pair optima on every pair simultaneously.
            count_order = int(sum(x) > sum(y)) - int(sum(x) < sum(y))
            self.assertEqual(shared, utility(t, [count_order] * 6))
            for p in signs:
                result = roles.pair(x, y, p)
                self.assertEqual(result["utility"], utility(t, p))
                self.assertEqual(result["shared_ceiling"], shared)
                self.assertEqual(result["role_ceiling"], separate)
                self.assertEqual(result["gap"], 0.5 * int(set(t) == {-1, 1}))
                self.assertAlmostEqual(result["over_shared"], utility(t, p) - shared)
                ex = result["exchange_counts"]
                if result["kind"] == "swap":
                    gain = (
                        2 * (ex["aligned"] - ex["opposed"])
                        + ex["partial_aligned"]
                        - ex["partial_opposed"]
                    )
                    self.assertAlmostEqual(utility(t, p), 0.5 + gain / 12)
                else:
                    self.assertEqual(sum(ex.values()), 0)

    def test_aggregate_ties_and_unavailable(self):
        rows = [roles.pair(x, y, truth(x, y)) for x, y in product(BITS, repeat=2)]
        summary = roles.summarize(rows)
        self.assertEqual(summary["pairs"], 64)
        self.assertEqual(summary["reader_comparisons"], 384)
        self.assertEqual(summary["half_credit"], 60)
        self.assertEqual(summary["both_tied"], 60)
        self.assertEqual(summary["unavailable"], 0)
        self.assertEqual(summary["swap_fraction"], 12 / 64)
        self.assertEqual(summary["varying_fraction"], 18 / 64)
        self.assertEqual(summary["gap"], 6 / 64)
        self.assertEqual(summary["swap_utility"], 1)
        self.assertEqual(summary["swap_exchanges"]["aligned"], 36)
        self.assertEqual(summary["by_kind"]["two_vs_one"]["shared_ceiling"], 5 / 6)
        self.assertEqual(summary["by_kind"]["identical"]["utility"], 0.5)
        self.assertEqual(summary["utility"], summary["role_ceiling"])
        self.assertEqual(summary["utility"], fmean(x["utility"] for x in rows))
        half = roles.pair([1, 0, 1], [1, 0, 1], [None, None, 1, -1, 0, 0])
        out = roles.summarize([half])
        self.assertEqual(out["utility"], 0.5)
        self.assertEqual(out["half_credit"], 6)
        self.assertEqual(out["unavailable"], 2)
        self.assertEqual(out["prediction_ties"], 2)
        self.assertEqual(out["both_tied"], 2)
        self.assertIsNone(out["by_kind"]["swap"])
        self.assertIsNone(out["swap_utility"])

    def test_reverse_orientation_and_missing_score(self):
        x, y = (1, 0, 0), (0, 1, 0)
        p = (0, 1, -1, None, 0, -1)
        q = [None if i is None else -i for i in p]
        self.assertEqual(roles.pair(x, y, p), roles.pair(y, x, q))
        row = roles.pair(x, y, [None] * 6)
        self.assertEqual(row["utility"], 0.5)
        self.assertEqual(row["unavailable"], 6)
        self.assertEqual(row["exchange_counts"]["unchanged"], 3)

    def test_reject_malformed(self):
        x, y = (1, 0, 0), (0, 1, 0)
        for bits in ((1, None, 0), (1, 0), (0, 0, 0, 0), ("A", "B", "A"), (1.0, 0, 0)):
            with self.assertRaises(ValueError):
                roles.pair(bits, y, [0] * 6)
        for p in ([0] * 5, [0] * 7, [True] * 6, [2] * 6, [float("nan")] * 6):
            with self.assertRaises(ValueError):
                roles.pair(x, y, p)
        with self.assertRaises(ValueError):
            roles.summarize([])
        with self.assertRaises(ValueError):
            roles.graded_exchanges(x, x, (1, 2, 3))
        with self.assertRaises(ValueError):
            roles.graded_exchanges(x, y, (1, 2, 3), -1)


class Graded(TestCase):
    def test_counterweights_on_a_swap(self):
        x, y = (1, 0, 0), (0, 1, 0)
        for delta, direction in (
            ((0.3, -0.3, 0), 1),
            ((-0.3, 0.3, 0), -1),
            ((0.3, -0.3, 3), 0),
            ((0.3, 0.3, 0), 0),
        ):
            rows = roles.graded_exchanges(x, y, delta)
            self.assertEqual([r["strict_reversal"] for r in rows], [direction] * 3)
        # Half shift 1/4 or 1/2. An exact boundary is a tie.
        self.assertEqual(
            [
                r["strict_reversal"]
                for r in roles.graded_exchanges(x, y, (1.5, -1.5, 0), 0.25)
            ],
            [0, 1, 0],
        )

    def test_direct_metrics_across_all_swap_pairs(self):
        rng = Random(261226)
        for x, y in product(BITS, repeat=2):
            if x == y or sum(x) != sum(y):
                continue
            gain = next(i for i in range(3) if x[i] > y[i])
            loss = next(i for i in range(3) if x[i] < y[i])
            for _ in range(12):
                base = [rng.uniform(0.5, 10) for _ in range(4)]
                left = [rng.uniform(0.1, 6) for _ in range(4)]
                right = [rng.uniform(0.1, 6) for _ in range(4)]
                delta = [(right[j] - left[j]) / base[j] for j in range(3)]
                diffs = []
                for w in ORDER:
                    h1 = metrics.predict(base, left, w, "010")["graded_htr"]
                    h2 = metrics.predict(base, right, w, "100")["graded_htr"]
                    diffs.append(h1 - h2)
                for tau in (0, 0.02):
                    predicted = [int(v > tau) - int(v < -tau) for v in diffs]
                    result = roles.pair(x, y, predicted)
                    self.assertGreaterEqual(
                        (result["utility"] - 0.5) * (delta[gain] - delta[loss]), 0
                    )
                    for r in roles.graded_exchanges(x, y, delta, tau):
                        i, j = r["positive_role_index"], r["negative_role_index"]
                        self.assertAlmostEqual(
                            r["midpoint"] + r["half_shift"], diffs[i]
                        )
                        self.assertAlmostEqual(
                            r["midpoint"] - r["half_shift"], diffs[j]
                        )
                        reversal = (
                            predicted[i] if predicted[i] * predicted[j] == -1 else 0
                        )
                        self.assertEqual(r["strict_reversal"], reversal)


if __name__ == "__main__":
    main(verbosity=2)
