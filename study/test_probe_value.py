"""Synthetic budget, paired-direction and resampling tests for the probe analysis."""

import copy
import json
from itertools import combinations, permutations, product
from random import Random
from statistics import fmean
from unittest import TestCase, main

import design
import probe_value as p

ALL = tuple(f"{i:04b}" for i in range(16))
PRIMARY = tuple(
    (a, b)
    for a, b in combinations(ALL, 2)
    if a[:3] != b[:3] and a[:3].count("1") == b[:3].count("1")
)
RELEVANT = tuple(a for a in ALL if a[:3] not in ("000", "111"))


def actions(style):
    out = {}
    for a in ALL:
        fields = tuple(map(int, a[:3]))
        out[a] = {
            "solve": fields,
            "flip": tuple(1 - x for x in fields),
            "receipt": (int(a[3]),) * 3,
            "flat": (1, 1, 1),
        }[style]
    return out


def panels(n=1):
    cases = [
        {"id": f"{f}-{j:02d}", "family": f} for f in design.FAMILIES for j in range(n)
    ]
    first = {c["id"]: {w: actions("solve") for w in "MLTS"} for c in cases}
    return cases, first, copy.deepcopy(first)


class Budget(TestCase):
    def test_exact_paid_access(self):
        paid = {
            "solver_prior": (),
            "hidden": ("0000",),
            "endpoints": ("0000", "1110"),
            "hidden_matched": ("0000", "0001"),
            "endpoints_matched": ("0000", "0001", "1110", "1111"),
            "other_receipt": RELEVANT,
            "full": RELEVANT,
        }
        self.assertEqual(set(p.METHODS), set(paid))
        self.assertEqual(len(RELEVANT), 12)

        class Tracked:
            def __init__(self):
                self.reads = []

            def __getitem__(self, key):
                self.reads.append(key)
                return (0, 0, 0)

        for method, keys in paid.items():
            panel = Tracked()
            result = p.predict(method, panel)
            self.assertCountEqual(result, RELEVANT)
            self.assertCountEqual(panel.reads, keys)

    def test_copying_by_field_and_receipt(self):
        first = actions("solve")
        first.update(
            {
                "0000": (1, 0, 0),
                "0001": (0, 1, 1),
                "1110": (0, 1, 1),
                "1111": (1, 0, 0),
                "1010": (0, 0, 0),
                "1011": (1, 1, 1),
            }
        )
        expected = {
            "solver_prior": ((1, 0, 1), (1, 0, 1)),
            "hidden": ((1, 0, 1), (1, 0, 1)),
            "endpoints": ((0, 0, 1), (0, 0, 1)),
            "hidden_matched": ((1, 0, 1), (1, 1, 1)),
            "endpoints_matched": ((0, 0, 1), (1, 1, 0)),
            "other_receipt": ((1, 1, 1), (0, 0, 0)),
            "full": ((0, 0, 0), (1, 1, 1)),
        }
        for method, pair in expected.items():
            scores = p.predict(method, first)
            self.assertEqual((scores["1010"], scores["1011"]), pair, method)
        with self.assertRaises(ValueError):
            p.predict("missing", first)
        with self.assertRaises(ValueError):
            p.predict("hidden", {"0000": (1, None, 0)})

    def test_priority_effect_requires_two_equal_nonzero_gains(self):
        vectors = tuple(product((0, 1), repeat=3))
        for h, e in product(vectors, repeat=2):
            first = {"0000": h, "1110": e}
            for method, shown in (("hidden", (1, 1, 1)), ("endpoints", e)):
                forecast = p.predict(method, first)
                delta = [x - y for x, y in zip(shown, h, strict=True)]
                for a, b in PRIMARY:
                    i = next(k for k in range(3) if a[k] > b[k])
                    j = next(k for k in range(3) if b[k] > a[k])
                    affected = delta[i] == delta[j] != 0
                    equal = sum(forecast[a]) - sum(forecast[b])
                    for w in permutations((3, 2, 1)):
                        gap = sum(
                            k * (x - y)
                            for k, x, y in zip(w, forecast[a], forecast[b], strict=True)
                        )
                        self.assertEqual(gap, w[i] * delta[i] - w[j] * delta[j])
                        self.assertEqual(affected, equal == 0 and gap != 0)
                        if equal:
                            self.assertGreater(gap * equal, 0)

    def test_perfect_solutions_and_inverted_endpoints(self):
        d = p.score_case(actions("solve"), actions("solve"))
        self.assertEqual(set(d["weighted"].values()), {1})
        self.assertEqual(set(d["unweighted"].values()), {0.5})
        self.assertEqual(set(d["unweighted_ties"].values()), {144})
        self.assertEqual(d["target_ties"], 0)
        d = p.score_case(actions("flip"), actions("flip"))
        self.assertEqual(d["weighted"]["hidden"], 0.5)
        self.assertEqual(d["weighted"]["hidden_matched"], 0.5)
        self.assertEqual(d["weighted"]["endpoints"], 1)
        self.assertEqual(d["weighted"]["solver_prior"], 0)

    def test_receipt_is_a_perfect_signal(self):
        d = p.score_case(actions("receipt"), actions("receipt"))
        self.assertEqual(d["target_ties"], 72)
        for mode in ("weighted", "unweighted"):
            self.assertEqual(d[mode]["full"], 0.75)
            self.assertEqual(d[mode]["other_receipt"], 0.25)
            self.assertEqual(d[mode]["endpoints_matched"], 0.75)
            self.assertEqual(d[mode]["hidden_matched"], 0.75)
            self.assertEqual(d[mode]["endpoints"], 0.5)
            self.assertEqual(d[mode]["hidden"], 0.5)
            self.assertEqual(set(d["same_receipt"][mode].values()), {0.5})
            self.assertEqual(d["mixed_receipt"][mode]["other_receipt"], 0)
            self.assertEqual(d["mixed_receipt"][mode]["full"], 1)


class Evaluation(TestCase):
    def test_direct_agreement_and_solver_against_rotating_target(self):
        rng = Random(382)

        def random_panel():
            return {a: tuple(rng.randrange(2) for _ in range(3)) for a in ALL}

        first, second = random_panel(), random_panel()
        got = p.score_case(first, second)
        for mode in ("weighted", "unweighted"):
            actual = []
            solver = []
            for a, b in PRIMARY:
                for w in permutations((1, 2, 3)):

                    def credit(gap, target):
                        return (
                            0.5
                            if not gap or not target
                            else float((gap > 0) == (target > 0))
                        )

                    k = w if mode == "weighted" else (1, 1, 1)
                    t = sum(
                        (x - y) * z
                        for x, y, z in zip(second[a], second[b], w, strict=True)
                    )
                    prior = sum(
                        z * (int(x) - int(y)) / 12
                        for x, y, z in zip(a[:3], b[:3], k, strict=True)
                    )
                    gap = sum(
                        (x - y) * z
                        for x, y, z in zip(first[a], first[b], k, strict=True)
                    )
                    actual.append(credit(gap, t))
                    solver.append(credit(prior, t))
            self.assertEqual(got[mode]["full"], fmean(actual))
            self.assertEqual(got[mode]["solver_prior"], fmean(solver))
        # Varying the test draw cannot change any of the predicted directions.
        for mode in ("weighted", "unweighted"):
            switched = p.score_case(first, actions("flat"))
            self.assertEqual(got[mode + "_ties"], switched[mode + "_ties"])
            self.assertEqual(set(switched[mode].values()), {0.5})

    def test_paired_case_bootstrap_and_grouping(self):
        cases, first, second = panels(24)
        rng = Random(658)
        gains = {}
        # All targets follow the disclosure mask. Writer predictions can
        # align, reverse, or tie, giving known weighted gains over no roles.
        for cid, writers in first.items():
            values = {m: rng.choice((-1, 0, 1)) for m in writers}
            for m, z in values.items():
                writers[m] = actions({-1: "flip", 0: "flat", 1: "solve"}[z])
            gains[cid] = fmean(values.values()) / 2
        d = p.compare(cases, first, second)
        json.dumps(d, allow_nan=False)
        self.assertEqual(d["overall"]["comparisons"], 55296)
        self.assertEqual(d["overall"]["weighted"]["solver_prior"], 1)
        self.assertEqual(d["overall"]["unweighted"]["solver_prior"], 0.5)
        self.assertEqual(d["calls_per_case_writer"]["hidden"], 1)
        for table in ("by_family", "by_writer"):
            self.assertTrue(all(x["comparisons"] == 13824 for x in d[table].values()))
            mean = fmean(x["weighted"]["full"] for x in d[table].values())
            self.assertAlmostEqual(mean, d["overall"]["weighted"]["full"])
        diff = d["weighted_minus_unweighted"]["full"]
        self.assertEqual(diff["clusters"], 96)
        self.assertEqual(diff["mean"], fmean(gains.values()))
        self.assertEqual(d["weighted_minus_solver"]["full"]["mean"], diff["mean"] - 0.5)
        self.assertEqual(d["unweighted_minus_solver"]["full"]["mean"], 0)
        strata = [
            [gains[f"{f}-{i:02d}"] for i in range(24)] for f in sorted(design.FAMILIES)
        ]
        random = Random(960612)
        means = sorted(
            sum(group[int(random.random() * 24)] for group in strata for _ in range(24))
            / 96
            for _ in range(5000)
        )
        self.assertEqual(diff["bootstrap95"], [means[124], means[4874]])

    def test_equal_budget_contrast_and_coverage(self):
        cases, first, second = panels()
        for k in first:
            for w in "MLTS":
                first[k][w] = second[k][w] = actions("receipt")
        outcomes = p.compare(cases, first, second)
        for mode in ("weighted", "unweighted"):
            diff = outcomes["probe_changes"][mode]["full_minus_other_receipt"]
            self.assertEqual(diff["bootstrap95"], [0.5, 0.5])
        incomplete = copy.deepcopy(first)
        del incomplete[cases[0]["id"]]["M"]
        with self.assertRaises(ValueError):
            p.compare(cases, incomplete, second)
        del second[cases[0]["id"]]["M"]["1000"]
        with self.assertRaises(ValueError):
            p.compare(cases, first, second)


if __name__ == "__main__":
    main()
