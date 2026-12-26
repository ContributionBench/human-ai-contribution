"""Fast arithmetic, data integrity and sample separation checks."""

import unittest
from collections import Counter
from itertools import product

import replay as r


class Integrity(unittest.TestCase):
    def test_full_tables(self):
        bits, loss = r.load()
        self.assertEqual(len(bits), 96 * 4 * 16)
        self.assertEqual(len(loss), 96 * 3 * 16)
        self.assertTrue(all(len(x) == 2 and len(x[0]) == len(x[1]) == 3
                            for x in bits.values()))

    def test_reject_incomplete_or_extended_input(self):
        lines = (r.HERE / "correctness.csv").read_bytes().splitlines()
        for data in (lines[:-1], lines + lines[-1:], lines[:3] + lines[2:],
                     [lines[0] + b",extra", *lines[1:]],
                     [lines[0], lines[1] + b",extra", *lines[2:]],
                     [lines[0], lines[1][:-1] + b"2", *lines[2:]]):
            with self.assertRaises(ValueError):
                r.parse(b"\n".join(data), decisions=True)

    def test_loss_schema_and_support(self):
        data = (r.HERE / "unit_losses.csv").read_bytes()
        value = data.splitlines()[1].split(b",")[3]
        for bad in (b"nan", b"-1", b"inf", b"0.00000000", b"0.00000001", b"1.000000009"):
            with self.assertRaises(ValueError):
                r.parse(data.replace(value, bad, 1), decisions=False)

    def test_fail_closed_comparison(self):
        self.assertEqual(r.compare({"x": [1, 2.0]}, {"x": [1, 2.0 + 1e-14], "y": 0}), 2)
        for ref in ({}, {"x": [0]}, {"x": [True, 2]}, {"x": [1, 2.0 + 1e-9]},
                    {"x": [1, float("nan")]}):
            with self.assertRaises(ValueError):
                r.compare({"x": [1, 2.0]}, ref)


class Measurement(unittest.TestCase):
    def test_primary_design(self):
        self.assertEqual(len(set(r.PAIRS)), 24)
        self.assertEqual(len(r.ROLES), 6)
        self.assertEqual(sum((a ^ b) & 1 for a, b in r.PAIRS), 12)
        for a, b in r.PAIRS:
            self.assertNotEqual(a >> 1, b >> 1)
            self.assertEqual((a >> 1).bit_count(), (b >> 1).bit_count())

    def test_receipt_and_priorities(self):
        base = (2, 2, 2, 10)
        scores = r.ratings(base, (1, 2, 2, 0), (3, 2, 1), 9)
        self.assertEqual(scores[r.MAIN], 0.25)
        self.assertEqual(scores["solver_prior"], 0.25)
        self.assertEqual(scores["raw_full"], 11 / 16)
        self.assertEqual(scores["binary_htr"], 0.25)
        other = r.ratings(base, (1, 2, 2, 10), (3, 2, 1), 8)
        self.assertEqual(scores[r.MAIN], other[r.MAIN])
        self.assertLess(other["raw_full"], scores["raw_full"])

    def test_margin_inclusive_and_swap_symmetry(self):
        self.assertEqual([r.sign(x, r.MARGIN) for x in (-0.021, -0.02, 0, 0.02, 0.021)],
                         [-1, 0, 0, 0, 1])
        for x, y in product(product((0, 1), repeat=3), repeat=2):
            signs = [r.sign(sum((a - b) * weight for a, b, weight in zip(x, y, w, strict=True)))
                     for w in r.ROLES]
            self.assertEqual(1 in signs and -1 in signs, x != y and sum(x) == sum(y))
            if x != y and sum(x) == sum(y):
                self.assertEqual(signs.count(1), signs.count(-1))

    def test_probe_information(self):
        # Sparse mappings guarantee that unpurchased responses are never read.
        self.assertEqual(r.probe_features({}, "solver_prior"), r.VISIBLE)
        one = r.probe_features({0: (0, 1, 0)}, "hidden")
        self.assertEqual(one[9], (1, 1, 0))
        two = r.probe_features({0: (0, 1, 0), 14: (0, 0, 1)}, "endpoints")
        self.assertEqual(two[9], (0, 1, 0))
        self.assertEqual(two[15], (0, 0, 1))

    def test_stratified_bootstrap(self):
        self.assertEqual(len(r.draws()), 5000)
        for sample in r.draws():
            self.assertEqual(Counter(map(r.family, sample)), dict.fromkeys(r.FAMILIES, 24))
        # Family means differ but resampling within each constant stratum cannot change the mean.
        self.assertEqual(r.describe([i // 24 for i in r.CASES])["bootstrap95"], [1.5, 1.5])

    def test_transfer_partitions(self):
        seen = Counter()
        for f in r.FAMILIES:
            train, test = r.split(f)
            self.assertFalse(set(test) & set(train))
            self.assertEqual({r.family(i) for i in test}, {f})
            self.assertEqual(len(train), 72)
            self.assertEqual(len(test), 24)
            seen.update(test)
        self.assertEqual(seen, dict.fromkeys(r.CASES, 1))

    def test_closed_form_ridge_and_clipping(self):
        fit = r.ridge([(0.0, 1.0), (1.0, 1.0)])
        predict = fit([0, 1], (0, 1))
        self.assertAlmostEqual(predict((1.0, 1.0)), 0.5 + 0.5 / (1 + r.LAMBDA))
        self.assertEqual(predict((0.5, 1.0)), 0.5)
        self.assertEqual(predict((-2, 1.0)), 0)
        self.assertEqual(predict((2, 1.0)), 1)


if __name__ == "__main__":
    unittest.main()
