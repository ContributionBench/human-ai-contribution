"""Check out-of-sample controls and paired bootstrap using the published rows."""

import unittest
from math import fsum
from statistics import fmean

from examples.updates import design, replay, transfer, validate


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev, _ = replay.index(replay.load("observations.json"))
        cls.rows = replay.load("transfer.json")
        cls.report = validate.results(cls.dev, cls.rows)

    def test_fresh_replay(self):
        self.assertEqual(self.report, replay.load("transfer-results.json"))
        self.assertEqual(self.report["usage"]["requests"], 2160)
        self.assertEqual(self.report["counts"]["distinct_pairs"], 70)
        for m in validate.WRITERS:
            self.assertLessEqual(
                self.report["counts"][m + " cutoff available"],
                self.report["counts"][m + " available"],
            )
        errors = self.report["mae"]
        overall = errors["overall"]
        for method, loss in overall.items():
            for group in (validate.WRITERS, transfer.FAMILIES):
                self.assertAlmostEqual(loss, fmean(errors[g][method] for g in group))
        for name, (gain, lo, hi) in self.report["paired"].items():
            a, b = name.split("_minus_")
            self.assertAlmostEqual(gain, overall[a] - overall[b])
            self.assertLessEqual(lo, hi)

    def test_only_development_data_in_regressions(self):
        # Independently check every normal equation on the original records.
        coefs = self.report["development_coefficients"]
        self.assertEqual(coefs, validate.fit(self.dev))
        for m in validate.WRITERS:
            products = {k: [[] for _ in v] for k, v in coefs[m].items()}
            for c in design.cases():
                votes = replay._reviews(c, self.dev, replay.STRONG)
                for w in design.WORLDS[1:]:
                    xs, _, y, _, _ = validate._row(self.dev, c, votes, m, w)
                    for k, x in xs.items():
                        residual = y - fsum(
                            v * a for v, a in zip(coefs[m][k], x, strict=True)
                        )
                        for group, t in zip(products[k], x, strict=True):
                            group.append(t * residual)
            for checks in products.values():
                for group in checks:
                    self.assertEqual(len(group), 320)
                    self.assertAlmostEqual(fsum(group), 0, places=9)

    def test_no_substituted_or_duplicate_responses(self):
        with self.assertRaises(ValueError):
            validate.results(self.dev, self.rows[1:] + [self.rows[1]])
        with self.assertRaises(ValueError):
            validate.results(
                self.dev, [replay.load("observations.json")[0]] + self.rows[1:]
            )
