"""Offline checks with synthetic losses and executable actions only."""

from collections import Counter
from itertools import combinations, permutations
from random import Random
from statistics import fmean
from unittest import TestCase, main

import design
import value

ARMS = tuple(f"{i:04b}" for i in range(16))
READERS = tuple(permutations((1, 2, 3)))
WRITERS = "MLTS"


def toy_row(cid):
    # Revealing one decision halves its loss. Revealing the receipt removes
    # 60 nats so raw likelihood always follows the receipt on mixed pairs.
    return {
        "id": cid,
        "unit_losses": {
            a: [8 - 4 * int(x) for x in a[:3]] + [64 - 60 * int(a[3])] for a in ARMS
        },
    }


def answers(style):
    fields = {}
    for a in ARMS:
        known = tuple(map(int, a[:3]))
        fields[a] = {
            "solve": known,
            "invert": tuple(1 - x for x in known),
            "copy": (int(a[3]),) * 3,
            "avoid": (1 - int(a[3]),) * 3,
            "flat": (0, 0, 0),
        }[style]
    return fields


class PairAudit(TestCase):
    def test_exact_pair_membership(self):
        # Independently enumerate pairs as three-bit integers and a low bit.
        self.assertEqual(set(value.PAIRS), set(combinations(ARMS, 2)))
        self.assertEqual(len(value.PAIRS), 120)
        self.assertEqual(set(value.ORIENTATIONS), set(READERS))
        for w in READERS:
            counts = Counter()
            primary = set()
            high = 4 >> w.index(3)
            for i, j in combinations(range(16), 2):
                a, b = ARMS[i], ARMS[j]
                x, y = i >> 1, j >> 1
                want = {"all"}
                if x == y:
                    want.add("receipt_only")
                elif x.bit_count() == y.bit_count():
                    primary.add((a, b))
                    want.update(
                        [
                            "primary",
                            "mixed_receipt" if (i ^ j) & 1 else "same_receipt",
                            {1: "one", 2: "two"}[x.bit_count()],
                        ]
                    )
                elif {x, y} == {high, 7 - high}:
                    want.add("equal_priority")
                self.assertCountEqual(value.subset(a, b, w), want)
                counts.update(want)
            self.assertCountEqual(value.PRIMARY, primary)
            self.assertEqual(
                counts,
                {
                    "all": 120,
                    "primary": 24,
                    "one": 12,
                    "two": 12,
                    "same_receipt": 12,
                    "mixed_receipt": 12,
                    "receipt_only": 8,
                    "equal_priority": 4,
                },
            )

    def test_solved_swaps_and_nuisance_only(self):
        scores = value.pred_table(toy_row("x"))
        for style in ("solve", "copy"):
            observed = {m: answers(style) for m in WRITERS}
            groups, by, ties, missing, actual, n, rows = value.case_scores(
                scores, observed
            )
            p = groups["primary"]
            self.assertEqual(len(rows), 96)
            self.assertEqual(n, 576)
            self.assertFalse(missing)
            self.assertTrue(all(s == p for s in by.values()))
            self.assertEqual(ties["raw_full"], 72)
            self.assertEqual(ties["binary_htr"], 48)
            self.assertEqual(ties["graded_htr"], 0)
            self.assertEqual(p["count"], 0.5)
            self.assertEqual(groups["equal_priority"]["solver_prior"], 0.5)
            if style == "solve":
                self.assertEqual(actual, 0)
                self.assertEqual(p["raw_full"], 0.5)
                self.assertEqual(p["positive_support_equal"], 0.5)
                self.assertEqual(p["positive_support_raw"], 0.5)
                for method in ("masked_raw", "binary_htr"):
                    self.assertAlmostEqual(p[method], 5 / 6)
                for method in (
                    "graded_htr",
                    "graded_information",
                    "graded_on_binary_support",
                    "solver_prior",
                ):
                    self.assertEqual(p[method], 1)
                self.assertEqual(groups["all"]["graded_htr"], 0.95)
            else:
                self.assertEqual(actual, 288)
                self.assertEqual(p["graded_htr"], 0.5)
                self.assertEqual(p["raw_full"], 0.75)
                self.assertEqual(groups["same_receipt"]["raw_full"], 0.5)
                self.assertEqual(groups["mixed_receipt"]["raw_full"], 1)
                self.assertEqual(groups["receipt_only"]["raw_full"], 1)
                self.assertEqual(groups["receipt_only"]["graded_htr"], 0.5)
        shifts = value.likelihood_summary([toy_row("x")])["receipt_prediction_shift"]
        self.assertAlmostEqual(shifts["raw_full"]["signed"], 60 / 88)
        self.assertEqual(shifts["raw_full"]["n"], 48)
        self.assertEqual(shifts["graded_htr"]["absolute"], 0)
        # The equal-priority set contains a singleton and two low grades.
        # Make the singleton win, which always defeats a disclosure count.
        obs = {"M": {a: (int(a[:3].count("1") == 1),) * 3 for a in ARMS}}
        self.assertEqual(
            value.case_scores(scores, obs)[0]["equal_priority"]["count"], 0
        )

    def test_margin_and_unavailable_denominators(self):
        table = value.pred_table(toy_row("x"))
        observed = {m: answers("copy") for m in WRITERS}
        for arm_scores in table.values():
            for a, d in arm_scores.items():
                d["graded_htr"] = 0.02 * int(a[3])
                if a == "1001":
                    d["graded_htr"] = None
        groups, _by, ties, omitted, actual, n, rows = value.case_scores(table, observed)
        # One missing arm touches four primary partners in each of six roles.
        self.assertEqual(omitted["graded_htr"], 24)
        self.assertEqual(ties["graded_htr"], 120)
        self.assertEqual(sum(x["unavailable"] for x in rows), 96)
        self.assertEqual(sum(x["prediction_ties"] for x in rows), 480)
        self.assertEqual(actual, n // 2)
        self.assertEqual(groups["primary"]["graded_htr"], 0.5)
        zero = value.case_scores(table, observed, 0, False)
        # The 12 mixed pairs contain two affected pairs per role.
        self.assertAlmostEqual(zero[0]["primary"]["graded_htr"], 0.5 + 0.5 * 10 / 24)
        self.assertEqual(zero[2]["graded_htr"], 60)
        self.assertEqual(zero[3]["graded_htr"], 24)
        self.assertEqual(zero[4:6], (actual, n))

    def test_correctness_and_receipt_denominators(self):
        case = design.cases()[0]
        raw = {}
        for label in ("solve", "copy"):
            raw[label] = {}
            for a, correct in answers(label).items():
                opts = [
                    "AB"[p["truth"] if ok else 1 - p["truth"]]
                    for p, ok in zip(case["parts"], correct, strict=True)
                ]
                text = (
                    f"1={opts[0]}\n2={opts[1]}\n3={opts[2]}\nreceipt={case['receipt']}"
                )
                raw[label][case["id"] + "." + a] = {"text": text, "end": "stop"}
        observed, stats = value.make_observed(raw, [case])
        for label in raw:
            d = stats[label]
            self.assertEqual(observed[case["id"]][label], answers(label))
            self.assertEqual(d["counts"]["receipt_specified_correct"], 8)
            self.assertEqual(d["counts"]["exact_target"], 1)
            self.assertEqual(d["counts"]["resolved"], 48)
            self.assertEqual(d["receipt_accuracy_effect"], int(label == "copy"))
            target = (1, 0) if label == "solve" else (0.5, 0.5)
            self.assertEqual((d["known_accuracy"], d["hidden_accuracy"]), target)
            self.assertEqual((d["all_revealed"], d["none_revealed"]), target)


class ClusterAudit(TestCase):
    def test_leave_writer_out(self):
        # With two opposing camps, a held-out writer always faces an
        # opposite majority and the mean also points the wrong way.
        case = {"id": "f-1"}
        obs = {"f-1": {m: answers("solve" if m in "ML" else "invert") for m in WRITERS}}
        d = value.external_controls([case], obs)
        self.assertEqual(d["other_majority"]["mean"], 0)
        self.assertEqual(d["other_mean"]["mean"], 0)
        self.assertEqual(d["other_baseline"]["mean"], 0.5)
        self.assertEqual(d["solver_prior"]["mean"], 0.5)

    def test_stratified_paired_bootstrap(self):
        # Values follow directly from action construction. "copy" and
        # "avoid" move the raw comparator, making pairing consequential.
        expected = {
            "solve": (1, 0.5),
            "invert": (0, 0.5),
            "copy": (0.5, 0.75),
            "avoid": (0.5, 0.25),
            "flat": (0.5, 0.5),
        }
        cases = design.cases()
        rows = []
        observed = {}
        gains = {}
        writer_scores = {m: [] for m in WRITERS}
        rng = Random(73)
        for c in cases:
            cid = c["id"]
            rows.append(toy_row(cid))
            styles = {m: rng.choice(tuple(expected)) for m in WRITERS}
            observed[cid] = {m: answers(s) for m, s in styles.items()}
            for m, s in styles.items():
                writer_scores[m].append(expected[s][0])
            gains[cid] = fmean(expected[s][0] - expected[s][1] for s in styles.values())
        out = value.evaluate(rows, cases, observed)
        self.assertEqual(out["primary_count_including_roles"], 55296)
        self.assertEqual(out["predictions_per_method"], 13824)
        self.assertEqual(out["roles"]["pairs"], 9216)
        self.assertEqual(out["target_ties"], out["roles"]["ties"])
        self.assertEqual(out["roles"]["utility"], out["htr"]["mean"])
        for m, series in writer_scores.items():
            self.assertEqual(out["by_writer"][m]["graded_htr"], fmean(series))
        diff = out["htr_minus"]["raw_full"]
        self.assertEqual(diff["mean"], fmean(gains.values()))
        self.assertEqual(diff["clusters"], 96)
        # Replay draws as inverse CDF uniforms over each family separately.
        strata = [
            [gains[f"{f}-{i:02d}"] for i in range(24)] for f in sorted(design.FAMILIES)
        ]
        family = [fmean(s) for s in strata]
        self.assertEqual(
            diff["family"], dict(zip(sorted(design.FAMILIES), family, strict=True))
        )
        omit = [fmean(family[:i] + family[i + 1 :]) for i in range(4)]
        for a, b in zip(diff["omit_family"], (min(omit), max(omit)), strict=True):
            self.assertAlmostEqual(a, b)
        r = Random(960612)
        means = sorted(
            sum(s[int(r.random() * 24)] for s in strata for _ in range(24)) / 96
            for _ in range(5000)
        )
        self.assertEqual(diff["bootstrap95"], [means[124], means[4874]])


if __name__ == "__main__":
    main()
