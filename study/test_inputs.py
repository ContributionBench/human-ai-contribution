"""Exhaustive allocation tests and synthetic end-to-end checks. No observation files."""
import json
import unittest
from fractions import Fraction
from itertools import permutations
from unittest.mock import patch

import inputs as q


def synthetic(cases, reverse=False, tied=False):
    return {
        c["id"]: {
            m: {
                a: (0, 0, 0) if tied else tuple(int(x) ^ reverse for x in a[:3])
                for a in q.MASKS
            }
            for m in q.value.WRITERS
        }
        for c in cases
    }


def predictions(cases, baseline=4):
    return [
        {"id": c["id"], "unit_losses": {
            a: [baseline - int(x) for x in a] for a in q.MASKS
        }}
        for c in cases
    ]


def brute_force(game):
    """Independent definition from all 24 disclosure orders."""
    total = [0] * 4
    for order in permutations(range(4)):
        mask = ["0"] * 4
        for i in order:
            before = game["".join(mask)]
            mask[i] = "1"
            total[i] += game["".join(mask)] - before
    return tuple(Fraction(x, 24) for x in total)


class AllocationTests(unittest.TestCase):
    def test_exhaustive_permutations_efficiency_and_dummy(self):
        # Each mask's indicator spans one basis vector of the full game space.
        for selected in q.MASKS:
            game = {a: int(a == selected) for a in q.MASKS}
            phi = q.allocations(game)["shapley"]
            self.assertEqual(phi, brute_force(game))
            self.assertEqual(sum(phi), game[q.FULL] - game[q.BASE])
        game = {a: 10 + 3 * int(a[:2] == "11") - 2 * int(a[2]) for a in q.MASKS}
        r = q.allocations(game)
        self.assertEqual(r["shapley"], (Fraction(3, 2), Fraction(3, 2), -2, 0))
        self.assertEqual(r["leave_one_out"], (3, 3, -2, 0))
        self.assertNotEqual(sum(r["leave_one_out"]), game[q.FULL] - game[q.BASE])

    def test_complementary_fields_can_reverse_the_ranking(self):
        game = {a: int(a[:2] == "11") + Fraction(3 * int(a[2]), 4) for a in q.MASKS}
        answer = q.allocations(game)
        phi, drop = answer["shapley"], answer["leave_one_out"]
        self.assertLess(phi[0], phi[2])
        self.assertGreater(drop[0], drop[2])
        self.assertEqual(phi[3], drop[3])

    def test_constant_additive_and_signed_values(self):
        for coeff in [(0, 0, 0, 0), (1, 2, 3, -1), (-5, 0, 2, 1)]:
            game = {a: 9 + sum(c * int(b) for b, c in zip(a, coeff)) for a in q.MASKS}
            for phi in q.allocations(game).values():
                self.assertEqual(phi, coeff)
        game = {a: int(a[:2] == "11") * 0.2 for a in q.MASKS}
        self.assertEqual(q.allocations(game)["shapley"][:2], (0.1, 0.1))

    def test_unsupported_masks_have_precise_scope(self):
        game = dict.fromkeys(q.MASKS, 2)
        game["0010"] = None
        self.assertEqual(q.allocations(game)["shapley"], (None,) * 4)
        self.assertEqual(q.allocations(game)["leave_one_out"], (0,) * 4)
        game["1110"] = None
        self.assertEqual(q.allocations(game)["leave_one_out"], (0, 0, 0, None))
        game["1111"] = None
        self.assertEqual(q.allocations(game)["leave_one_out"], (None,) * 4)
        for bad in (True, float("nan"), float("inf"), "wrong"):
            with self.assertRaises(ValueError):
                q.allocations({**game, "0000": bad})
        del game["0000"]
        with self.assertRaises(ValueError):
            q.allocations(game)

    def test_reader_rotation_and_receipt_spillover(self):
        answers = {a: tuple(map(int, a[:3])) for a in q.MASKS}
        for w in q.value.ORIENTATIONS:
            self.assertEqual(q.behavioral_shapley(answers, w), tuple(Fraction(j, 6) for j in w) + (0,))
        responses = {a: (int(a[3]), 0, 0) for a in q.MASKS}
        self.assertEqual(q.behavioral_shapley(responses, q.FIXED), (0, 0, 0, Fraction(1, 2)))
        with self.assertRaises(ValueError):
            q.behavioral_shapley(answers, (2, 2, 2))
        with self.assertRaises(ValueError):
            q.behavioral_shapley({**answers, "1100": (1, 0, None)}, q.FIXED)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.cases = q.design.cases()[::24]
        self.first = synthetic(self.cases)
        self.records = predictions(self.cases)

    def test_two_groups_two_draws_balanced_and_paired(self):
        observed, stats = q.targets(self.cases, self.first, self.first)
        report = q.evaluate(self.cases, self.records, observed)
        self.assertEqual(set(report), {"decision", "receipt"})
        for group, d in report.items():
            self.assertEqual(d["predictions_per_method"], 4 * 6 * 3)
            self.assertEqual(stats[group]["comparisons"], 4 * 6 * 3 * 4)
            self.assertEqual(stats[group]["mean"], 1)
            self.assertEqual(d["first"], d["second"])
            self.assertEqual(d["first"], d["both"])
            self.assertEqual(d["fixed_321"], d["both"])
            for kind in q.KINDS:
                self.assertEqual(d["both"][kind]["graded_htr"], 1)
                self.assertEqual(d["both"][kind]["raw_full"], 0.5)
                self.assertEqual(d["both"][kind]["solver_prior"], 1)
                self.assertEqual(d["ties"][kind]["raw_full"], 4 * 6 * 3)
            self.assertEqual(d["shapley_htr_minus"]["raw_full"]["bootstrap95"], [0.5, 0.5])
            self.assertEqual(d["shapley_minus_leave_one_out"]["solver_prior"]["mean"], 0)
        self.assertEqual(report["decision"]["both"]["shapley"]["positive_support_raw"], 0.5)
        self.assertEqual(report["receipt"]["both"]["shapley"]["positive_support_raw"], 1)

    def test_draw_disagreement_and_tie_are_distinct(self):
        for tied in [False, True]:
            second = synthetic(self.cases, reverse=True, tied=tied)
            observed, stats = q.targets(self.cases, self.first, second)
            report = q.evaluate(self.cases, self.records, observed)
            for group in q.GROUPS:
                d = report[group]
                self.assertEqual(stats[group]["mean"], 0.5 if tied else 0)
                self.assertEqual(d["first"]["shapley"]["graded_htr"], 1)
                self.assertEqual(d["second"]["shapley"]["graded_htr"], 0.5 if tied else 0)
                self.assertEqual(d["both"]["shapley"]["graded_htr"], 0.75 if tied else 0.5)
        _, tied_stats = q.targets(self.cases, second, second)
        self.assertEqual(tied_stats["decision"]["mean"], 0.5)

    def test_margin_sensitivity_and_undefined_predictions(self):
        observed, _ = q.targets(self.cases, self.first, self.first)
        record = predictions(self.cases, baseline=100)
        report = q.evaluate(self.cases, record, observed)
        for group in report.values():
            self.assertEqual(group["both"]["shapley"]["graded_htr"], 0.5)
            self.assertEqual(group["zero_margin"]["shapley"]["graded_htr"], 1)
        self.assertEqual(q.value.direction(q.MARGIN, 0, q.MARGIN), 0)
        self.assertEqual(q.value.direction(-q.MARGIN, 0, q.MARGIN), 0)
        for row in self.records:
            row["unit_losses"]["0001"][0] = float("nan")
        group = q.evaluate(self.cases, self.records, observed)["decision"]
        self.assertEqual(group["both"]["shapley"]["graded_htr"], 0.5)
        self.assertEqual(group["both"]["leave_one_out"]["graded_htr"], 1)
        self.assertEqual(group["unavailable"]["shapley"]["graded_htr"], 4 * 6 * 3)
        self.assertEqual(group["ties"]["shapley"]["graded_htr"], 0)

    def test_incomplete_or_misaligned_input_rejected(self):
        observed, _ = q.targets(self.cases, self.first, self.first)
        with self.assertRaises(ValueError):
            q.evaluate(self.cases, self.records[::-1], observed)
        with self.assertRaises(ValueError):
            q.evaluate(self.cases, self.records[:-1], observed)
        with self.assertRaises(ValueError):
            q.targets(self.cases, self.first, {})
        key = self.cases[0]["id"]
        del self.first[key]["L"]
        with self.assertRaises(ValueError):
            q.targets(self.cases, self.first, self.first)

    def test_replay_wiring_uses_only_synthetic_inputs(self):
        # Intercept all data access. No actual archives are opened.
        hosted = {
            m: {c["id"] + "." + a: {"text": q.design.anchor(c)["target"], "end": "stop"}
                for c in self.cases for a in q.MASKS}
            for m in q.value.WRITERS
        }

        def fake_read(path, anchor_path):
            return {"model": path.name.split(".")[0]}, self.records

        with (
            patch.object(q.design, "cases", return_value=self.cases),
            patch.object(q.obs, "panel_data", return_value=hosted) as load_first,
            patch.object(q.repeat, "load_second", return_value=hosted) as load_second,
            patch.object(q.obs, "read_member", return_value=b"synthetic") as load,
            patch.object(q.unit_archive, "read", side_effect=fake_read),
            patch.object(q.Path, "write_bytes", return_value=0),
        ):
            output = q.replay()
        self.assertEqual(load_first.call_args.args[0], "value")
        load_second.assert_called_once()
        self.assertEqual([c.args[0] for c in load.call_args_list],
                         ["traces/" + m + ".jsonl.gz" for m in ("q3", "q25", "smol")])
        self.assertEqual(set(output["evaluators"]), {"q3", "q25", "smol"})
        self.assertEqual(output["repeatability"]["receipt"]["mean"], 0.5)
        json.dumps(output, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
