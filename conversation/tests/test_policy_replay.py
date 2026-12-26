"""Exact checks for synthetic policy replay, no model or participant calls."""
import unittest
from fractions import Fraction as Q
from itertools import product
from conversation_xie.policy_replay import Policy, effects, bounds, necessity_bounds, scenario


class Replay(unittest.TestCase):
    def setUp(self):
        self.p = Policy(Q(3, 4), (Q(1, 4), Q(3, 4)), (Q(1, 8), Q(5, 8), Q(3, 8), Q(7, 8)))
        self.r = (Q(1, 4), Q(3, 4), Q(1, 2), Q(1))

    def test_law_is_complete(self):
        law = self.p.law()
        self.assertEqual(len(law), 8)
        self.assertEqual(sum(law.values()), 1)
        self.assertTrue(all(p > 0 for p in law.values()))
        self.assertEqual(law[1, 1, 1], Q(63, 128))
        self.assertEqual(self.p.rate(), Q(5, 8))

    def test_replay_including_cancellation(self):
        for i in range(17):
            q = Q(i, 16)
            result = effects(self.p, Policy(q, self.p.endorse, self.r))
            self.assertEqual(result["terminal_rule"], Q(-1, 8))
            self.assertEqual(result["endorsement_rule"], 0)
            self.assertEqual(result["proposal_rule_including_later_response"], Q(3, 8) - q/2)
            self.assertEqual(result["total"], Q(1, 4) - q/2)

    def test_every_deterministic_reference(self):
        for b in product((0, 1), repeat=7):
            a = b[0]
            u = b[1+a]
            y = b[3+2*a+u]
            reference = Policy(a, b[1:3], b[3:])
            self.assertEqual(reference.rate(), y)
            result = effects(self.p, reference)
            total = result.pop("total")
            self.assertEqual(total, sum(result.values()))
            self.assertEqual(total, self.p.rate() - y)

    def test_bounds_and_attaining_policies(self):
        boxes = scenario()["sensitivity"]
        for name, expected in [
            ("proposal_unknown", (Q(-1, 4), Q(1, 4))),
            ("proposal_and_endorsement_unknown", (Q(-3, 8), Q(3, 8))),
            ("all_reference_kernels_unknown", (Q(-3, 8), Q(5, 8))),
            ("proposal_in_1_8_to_3_8", (Q(1, 16), Q(3, 16))),
        ]:
            self.assertEqual(boxes[name]["total_bounds"], expected)
            for key, outcome in zip(("lower_witness", "upper_witness"), expected):
                b = boxes[name][key]
                self.assertEqual(self.p.rate() - Policy(b[0], b[1:3], b[3:]).rate(), outcome)

    def test_coupling_bounds_attained(self):
        for i, j in product(range(1, 9), range(9)):
            p, r = Q(i, 8), Q(j, 8)
            feasible = [Q(k, i) for k in range(i + 1) if 0 <= j-(i-k) <= 8-i]
            self.assertEqual(necessity_bounds(p, r), (min(feasible), max(feasible)))
        self.assertEqual(necessity_bounds(Q(5, 8), Q(5, 8)), (0, Q(3, 5)))
        self.assertIsNone(necessity_bounds(0, 1))

    def test_bad_input_is_rejected(self):
        for q in (-1, 2, 0.3, True):
            with self.assertRaises(ValueError):
                Policy(q, self.p.endorse, self.p.include)
        with self.assertRaises(ValueError):
            bounds(self.p, ((1, 0),) * 7)
        with self.assertRaises(ValueError):
            Policy(0, (1,), self.r)


if __name__ == "__main__":
    unittest.main()
