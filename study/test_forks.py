"""Synthetic checks of constrained-action estimands. No traces or APIs needed."""

import json
import math
from itertools import permutations, product
from unittest import TestCase, main

import fork_units as fu
import forks
import value


def logs(probs, mass=0.5):
    return {
        k: [math.log(mass * x), math.log(mass * (1 - x))]
        for k, x in zip(fu.PRIORS, probs, strict=True)
    }


def fixture(delta=0.5):
    truth = "BAB"
    trees = {}
    loss = {}
    correct = {}
    inverse = {}
    for a in value.ARMS:
        # Each revealed value changes accuracy from .25 to .25 + delta.
        correct[a] = tuple(map(int, a[:3]))
        inverse[a] = tuple(1 - x for x in correct[a])
        pa = [0.25 + delta * ok for ok in correct[a]]
        branches = []
        for history in fu.PRIORS:
            j = len(history)
            branches.append(pa[j] if truth[j] == "A" else 1 - pa[j])
        trees[a] = forks.tree(logs(branches), truth)
        loss[a] = [8 - 4 * x for x in correct[a]] + [64 - 60 * int(a[3])]
    return ({"unit_losses": loss}, trees, {"M": correct, "S": inverse}, {"q3": correct})


class Grammar(TestCase):
    def test_prefix_and_marginal_are_distinct(self):
        probabilities = (0.8, 0.9, 0.2, 0.6, 0.4, 0.7, 0.1)
        p = dict(zip(fu.PRIORS, probabilities, strict=True))
        for truth in fu.TRIPLES:
            z = forks.tree(logs(probabilities), truth)
            for s in fu.TRIPLES:
                path = math.prod(
                    p[s[:i]] if t == "A" else 1 - p[s[:i]] for i, t in enumerate(s)
                )
                bits = tuple(int(a == b) for a, b in zip(s, truth, strict=True))
                self.assertAlmostEqual(z["joint"][bits], path)
            self.assertEqual(z["choices"], (0, 0, 0))
            self.assertEqual(z["fork_greedy"], tuple(int(t == "A") for t in truth))
        z = forks.tree(logs(probabilities), "BAA")
        self.assertAlmostEqual(z["truth_prefix"][1], 0.2)
        self.assertAlmostEqual(z["choice_token"][1], 0.1)
        self.assertAlmostEqual(z["marginal"][1], 0.76)
        self.assertAlmostEqual(z["truth_prefix"][2], 0.7)
        self.assertAlmostEqual(
            z["marginal"][2],
            0.8 * (0.9 * 0.6 + 0.1 * 0.4) + 0.2 * (0.2 * 0.7 + 0.8 * 0.1),
        )

    def test_outside_mass_and_greedy_tie(self):
        q = (0.5,) * 7
        a = forks.tree(logs(q, 0.1), "BBB")
        b = forks.tree(logs(q, 0.8), "BBB")
        self.assertEqual(a["marginal"], b["marginal"])
        self.assertNotEqual(a["choice_token"], b["choice_token"])
        self.assertEqual(a["fork_greedy"], (0, 0, 0))
        self.assertEqual(a["joint"], dict.fromkeys(product(range(2), repeat=3), 1 / 8))
        damaged = logs(q)
        del damaged["BA"]
        with self.assertRaises(ValueError):
            forks.tree(damaged, "AAA")

    def test_draws_equal_all_64_joint_comparisons(self):
        left = forks.tree(logs((0.8, 0.9, 0.2, 0.6, 0.4, 0.7, 0.1)), "ABB")["joint"]
        right = forks.tree(logs((0.3, 0.1, 0.9, 0.5, 0.4, 0.8, 0.6)), "ABB")["joint"]
        for w in permutations((3, 2, 1)):
            expected = ties = 0
            for (x, p), (y, q) in product(left.items(), right.items()):
                diff = sum(k * (a - b) for k, a, b in zip(w, x, y, strict=True))
                expected += p * q * ((diff > 0) - (diff < 0))
                ties += p * q * (diff == 0)
            a, b = forks.draw_target(
                forks.reward_distribution(left, w), forks.reward_distribution(right, w)
            )
            self.assertAlmostEqual(a, expected)
            self.assertAlmostEqual(b, ties)
            self.assertAlmostEqual((1 + a) / 2, (1 + expected - ties) / 2 + ties / 2)

    def test_mean_and_draw_ordering_can_reverse(self):
        # Left earns six with probability .4 and zero otherwise. Right always earns one.
        left = (0.6, 0, 0, 0, 0, 0, 0.4)
        right = (0, 1, 0, 0, 0, 0, 0)
        self.assertGreater(sum(i * p for i, p in enumerate(left)), 1)
        gap, tie = forks.draw_target(left, right)
        self.assertAlmostEqual(gap, -0.2)
        self.assertEqual(tie, 0)


class Transfer(TestCase):
    def test_every_fixed_method_matches_main_replay(self):
        row, trees, hosted, local = fixture()
        d = forks.case_scores(row, trees, hosted, local)
        for name, obs in (("hosted", hosted), ("local", local)):
            for margin, field in ((0.02, "primary"), (0, "zero_margin")):
                ref = value.case_scores(value.pred_table(row), obs, margin, False)
                for m in forks.FIXED:
                    self.assertEqual(d[name][field][m], ref[0]["primary"][m])
                    if margin:
                        self.assertEqual(d["ties"][m], ref[2][m])
                        self.assertEqual(d["omitted"][m], ref[3][m])
                        for g, x in ref[1].items():
                            self.assertEqual(d[name]["by_writer"][g][m], x[m])
        self.assertEqual(d["hosted"]["comparisons"], 288)
        self.assertEqual(d["local"]["comparisons"], 144)
        for m in set(forks.METHODS) - set(forks.FIXED):
            self.assertEqual(d["hosted"]["primary"][m], 0.5)
            self.assertEqual(d["local"]["primary"][m], 1)
            self.assertEqual(d["expected"]["primary"][m], 1)
            self.assertGreater(d["draws"]["primary"][m], 0.5)
        for name in forks.TARGETS:
            self.assertLessEqual(
                max(d[name]["zero_margin"].values()), d[name]["oracle"] + 1e-14
            )

    def test_probability_vs_log_gain_and_margin(self):
        row, trees, hosted, local = fixture(0.01)
        p = forks.predictions(row, trees, (3, 2, 1))["1000"]
        self.assertAlmostEqual(p["marginal"], 0.255)
        self.assertAlmostEqual(
            p["marginal_htr"], (1 - math.log(0.26) / math.log(0.25)) / 2
        )
        d = forks.case_scores(row, trees, hosted, local)
        self.assertEqual(d["expected"]["primary"]["marginal"], 0.5)
        self.assertEqual(d["expected"]["zero_margin"]["marginal"], 1)
        self.assertEqual(d["ties"]["marginal"], 144)
        self.assertEqual(d["zero_ties"]["marginal"], 0)
        out = forks.summarize({"a-1": d, "b-1": d})
        json.dumps(out, allow_nan=False)
        self.assertEqual(out["expected"]["htr_minus"]["marginal"]["mean"], 0.5)
        self.assertEqual(out["diagnostics"]["predictions_per_method"], 288)
        self.assertEqual(out["hosted"]["comparisons"], 576)

    def test_constant_tree_and_unsupported_reference(self):
        row, trees, hosted, local = fixture(0)
        d = forks.case_scores(row, trees, hosted, local)
        self.assertEqual(d["expected"]["target_tie_fraction"], 1)
        for name in ("expected", "draws"):
            self.assertEqual(set(d[name]["primary"].values()), {0.5})
        trees["0000"] = forks.tree({k: [0, -1000] for k in fu.PRIORS}, "AAA")
        d = forks.case_scores(row, trees, hosted, local)
        self.assertEqual(d["omitted"]["marginal_htr"], 144)
        self.assertEqual(d["local"]["primary"]["marginal_htr"], 0.5)
        del trees["1111"]
        with self.assertRaises(ValueError):
            forks.case_scores(row, trees, hosted, local)

    def test_local_coverage_and_types(self):
        row = {"id": "x", "text": "1=A", "completed": False}
        self.assertEqual(forks._local([row], {"x"})["x"]["end"], "length")
        for rows in ([], [row, row], [dict(row, completed=1)], [dict(row, id="y")]):
            with self.assertRaises(ValueError):
                forks._local(rows, {"x"})


if __name__ == "__main__":
    main()
