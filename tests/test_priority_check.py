"""The choice stage and the held-out scoring stage receive disjoint cells."""

import unittest
from fractions import Fraction

from examples.ideas import priority_check as pc


class PriorityTests(unittest.TestCase):
    def test_original_scores_and_exact_ties(self):
        scores = pc.fixed((4, 2, 2, 12), (2, 1, 2, 0), (3, 2, 1))
        self.assertEqual(scores, (Fraction(3, 4), Fraction(5, 12)))
        self.assertEqual(pc.best({2: 0, 4: 1, 8: 1}), (4, 8))
        with self.assertRaises(ValueError):
            pc.freeze({}, {}, 3)

    def test_no_held_out_access_and_released_values(self):
        bits, losses = pc.data.load()
        # Missing keys raise if a policy reads any candidate response or draw two.
        first = {k: {0: row[0]} for k, row in bits.items() if k[2] == 0}
        for budget, arms, expected in (
            (1, (2, 4, 8), (68.82, 61.72, 62.75, 70.71, 312, 0.33, 3.41)),
            (2, (6, 10, 12), (81.58, 75.69, 74.31, 81.68, 1284, -1.24, 1.30)),
        ):
            fixed = {k: v for k, v in losses.items() if k[2] in (0, *arms)}
            plan = pc.freeze(first, fixed, budget)
            self.assertEqual(len(plan), 96 * 4 * 6)
            for (_, _, weights), choices in plan.items():
                self.assertEqual(choices["uniform"], arms)
                top = sum(8 >> i for i, w in enumerate(weights) if w > 3 - budget)
                self.assertEqual(choices["priority"], (top,))
                for winners in choices.values():
                    self.assertTrue(winners and set(winners) <= set(arms))

            # Scoring is restricted to the held-out replies on the eligible arms.
            second = {k: {1: row[1]} for k, row in bits.items() if k[2] in arms}
            out = pc.evaluate(plan, second)
            for name, value in zip(
                ("priority", "q3.raw_full", "q3.graded_htr", "hidden_probe"),
                expected[:4],
            ):
                self.assertAlmostEqual(out[name]["accuracy"] * 100, value, places=2)
            probe = out["hidden_probe"]
            self.assertEqual(probe["ties"], expected[4])
            for x, y in zip(probe["paired95"], expected[5:]):
                self.assertAlmostEqual(100 * x, y, places=2)

            # Independent exact arithmetic, sharing weight evenly across ties.
            utilities = []
            for (i, j, w), choices in plan.items():
                winners = choices["hidden_probe"]
                points = sum(
                    w[t] * second[i, j, a][1][t] for a in winners for t in range(3)
                )
                utilities.append(Fraction(points, 6 * len(winners)))
            self.assertAlmostEqual(probe["accuracy"], float(sum(utilities) / len(plan)))


if __name__ == "__main__":
    unittest.main()
