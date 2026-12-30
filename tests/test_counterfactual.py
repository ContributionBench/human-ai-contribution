"""A five-arm decision with scripted observations only."""

import json
import unittest
from collections import Counter
from copy import deepcopy
from itertools import pairwise, permutations
from pathlib import Path
from unittest.mock import Mock, call

from contributionbench.counterfactual import (
    ARMS,
    plan_decision,
    replay_decision,
    test_decision,
)
from examples.ideas.design import cases, decision_prompt


def example():
    path = Path(__file__).resolve().parents[1] / "examples" / "ideas" / "decision.json"
    return json.loads(path.read_text(encoding="utf-8"))


def reverse_key(case):
    for arm in case["arms"]:
        arm["expected"] = {"A": "B", "B": "A", "X": "X"}[arm["expected"]]


class DecisionTests(unittest.TestCase):
    def test_choices_cannot_insert_labels_or_include_outer_whitespace(self):
        model = Mock()
        for code in ("A", "B", "X"):
            for value in (
                "North\nB: West",
                "Unknown\rA: South",
                "East\u2028X: North",
                " West",
                "South\t",
                "North\n",
            ):
                with self.subTest(code=code, value=value):
                    case = example()
                    case["choices"][code] = value
                    with self.assertRaisesRegex(ValueError, "single trimmed line"):
                        plan_decision(case)
                    with self.assertRaisesRegex(ValueError, "single trimmed line"):
                        test_decision(case, model, seed=17)
        model.assert_not_called()

    def test_seeded_schedule_balances_positions_and_neighbors(self):
        case = example()
        for seed in (0, 19, -19, -(2**63), 2**63 - 1):
            report = test_decision(case, lambda _: "A", repeats=23, seed=seed)
            self.assertEqual(report["seed"], seed)
            order = report["order"]
            self.assertEqual(len(order), 115)
            rows = [order[i : i + 5] for i in range(0, len(order), 5)]
            for row in rows:
                self.assertCountEqual(row, ARMS)
            for i in range(0, len(rows), 5):
                for column in zip(*rows[i : i + 5]):
                    self.assertEqual(len(set(column)), len(column))
            for i in (0, 10):
                neighbors = Counter(
                    pair for row in rows[i : i + 10] for pair in pairwise(row)
                )
                self.assertEqual(neighbors, dict.fromkeys(permutations(ARMS, 2), 2))
        self.assertNotEqual(
            plan_decision(case, repeats=10, seed=-19),
            plan_decision(case, repeats=10, seed=19),
        )
        self.assertNotEqual(
            plan_decision(case, repeats=10, seed=19),
            plan_decision(dict(case, id="second"), repeats=10, seed=19),
        )

    def test_seeded_grading_follows_the_recorded_requests(self):
        case = example()
        prompts = dict(zip(ARMS, plan_decision(case)))
        keys = {prompts[a["id"]]: a["expected"] for a in case["arms"]}
        preview = plan_decision(case, repeats=13, seed=0)
        self.assertEqual(preview[:5], plan_decision(case, seed=0))
        case["arms"].reverse()
        observed = Mock(side_effect=keys.__getitem__)
        result = test_decision(case, observed, repeats=13, seed=0)
        self.assertTrue(result["passed"])
        self.assertEqual([call(p) for p in preview], observed.call_args_list)
        self.assertEqual(result["codes"], [keys[p] for p in preview])
        self.assertEqual([prompts[k] for k in result["order"]], preview)
        self.assertEqual(
            result["order"][:5],
            ["full", "changed", "omitted", "paraphrase", "distractor"],
        )
        saved = json.loads(json.dumps(result))
        self.assertEqual(replay_decision(case, saved), result)
        # Raw codes can change. Regrade them and ignore the stale summary.
        saved["codes"][1] = None
        edited = replay_decision(case, saved)
        self.assertEqual(edited["arms"]["changed"]["codes"], [None] + ["B"] * 12)
        self.assertEqual(edited["correct"], 64)
        self.assertFalse(edited["paired_correct"])
        self.assertTrue(edited["controls_stable"])
        self.assertFalse(edited["passed"])
        reverse_key(case)
        self.assertEqual(plan_decision(case, repeats=13, seed=0), preview)
        with self.assertRaises(ValueError):
            replay_decision(case, saved)

    def test_seeded_replay_rejects_schedule_tampering(self):
        case = example()
        old = test_decision(case, lambda _: "A")
        self.assertNotIn("seed", old)
        self.assertNotIn("order", old)
        result = test_decision(case, lambda _: "A", seed=0)
        other = test_decision(case, lambda _: "A", seed=1)
        for altered in (
            dict(result, order=result["order"][::-1]),
            dict(result, order=result["order"][:-1]),
            dict(result, seed=1, order=other["order"]),
            dict(result, seed=False),
            dict(result, seed=None),
            {k: v for k, v in result.items() if k != "order"},
            {k: v for k, v in result.items() if k != "seed"},
            {k: v for k, v in result.items() if k not in ("seed", "order")},
            dict(old, order=list(ARMS)),
            dict(old, seed=0, order=result["order"]),
        ):
            with self.assertRaises(ValueError):
                replay_decision(case, altered)

    def test_invalid_seed_rejected_before_calls(self):
        judge = Mock()
        for seed in (False, True, 1.0, "3", 2**63, -(2**63) - 1):
            with self.assertRaises(ValueError):
                plan_decision(example(), seed=seed)
            with self.assertRaises(ValueError):
                test_decision(example(), judge, seed=seed)
        judge.assert_not_called()

    def test_matches_experimental_requests_and_keys(self):
        for i, original in enumerate(cases()):
            case = {k: original[k] for k in ("id", "question", "choices", "arms")}
            if not i:
                self.assertEqual(case, example())
            prompts = [decision_prompt(case, arm) for arm in case["arms"]]
            correct = [arm["expected"] for arm in case["arms"]]
            case["arms"].reverse()
            self.assertEqual(plan_decision(case, repeats=2), prompts * 2)
            model = Mock(side_effect=correct * 2)
            result = test_decision(case, model, repeats=2)
            self.assertEqual(model.call_args_list, [call(s) for s in prompts * 2])
            self.assertEqual(result["requests"], 10)
            self.assertTrue(result["paired_correct"])
            self.assertTrue(result["controls_stable"])
            self.assertTrue(result["abstained"])
            self.assertTrue(result["passed"])
            self.assertEqual(result["codes"], correct * 2)
            self.assertEqual(result["accuracy"], 1.0)

    def test_no_key_or_metadata_leakage(self):
        case = example()
        prompts = plan_decision(case)
        case["id"] = "answer_key"
        reverse_key(case)
        self.assertEqual(plan_decision(case), prompts)
        case["question"] = "谁付款？"
        case["choices"] = {"X": "证据不足", "B": "卖方", "A": "买方"}
        self.assertTrue(
            plan_decision(case)[0].endswith("\n谁付款？\nA: 买方\nB: 卖方\nX: 证据不足")
        )

    def test_constant_wrong_and_wrong_way_switch(self):
        for responses in ("BBBBX", "BBABX", "XXXXX"):
            result = test_decision(example(), Mock(side_effect=list(responses)))
            self.assertFalse(result["passed"])
            self.assertFalse(result["paired_correct"])
            self.assertTrue(result["controls_stable"])
            self.assertTrue(result["abstained"])

    def test_independent_draws_have_no_matched_repeat_assumption(self):
        # Identical marginal responses but opposite pairings of full and changed.
        results = []
        for codes in ("AABAXBBAAX", "AAAAXBBBAX"):
            result = test_decision(example(), Mock(side_effect=list(codes)), repeats=2)
            self.assertFalse(result["paired_correct"])
            self.assertFalse(result["controls_stable"])
            self.assertEqual(result["arms"]["changed"]["accuracy"], 0.5)
            self.assertEqual(result["arms"]["full"]["accuracy"], 0.5)
            self.assertEqual(result["correct"], 7)
            self.assertEqual(result["invalid"], 0)
            self.assertFalse(result["passed"])
            results.append(
                {k: v for k, v in result.items() if k not in ("codes", "arms")}
            )
        self.assertEqual(*results)

    def test_each_diagnostic_fails_separately(self):
        for codes, flag in (
            ("ABBAX", "paraphrase_stable"),
            ("AABBX", "distractor_stable"),
            ("AABAA", "abstained"),
        ):
            result = test_decision(example(), Mock(side_effect=list(codes)))
            self.assertFalse(result[flag])
            self.assertFalse(result["passed"])
            self.assertTrue(result["paired_correct"])
            self.assertEqual(result["correct"], 4)

    def test_invalid_replies_are_errors_and_raw_text_stays_private(self):
        judge = Mock(side_effect=["  A\n", "a", "B. private data", None, "X\nA"])
        result = test_decision(example(), judge)
        self.assertEqual(result["codes"], ["A", None, None, None, None])
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["accuracy"], 0.2)
        self.assertEqual(result["invalid"], 4)
        self.assertEqual(result["arms"]["changed"]["invalid"], 1)
        self.assertFalse(result["controls_stable"])
        self.assertFalse(result["abstained"])
        self.assertNotIn("private data", json.dumps(result))
        self.assertNotIn("Alder", json.dumps(result))
        self.assertEqual(
            replay_decision(example(), json.loads(json.dumps(result))), result
        )

    def test_replay_recomputes_scores_and_checks_inputs(self):
        case = example()
        result = test_decision(case, lambda _: "A")
        case["arms"].reverse()
        altered = dict(result, passed=True, accuracy=1, arms={})
        self.assertEqual(replay_decision(case, altered), result)
        for change in (
            {"codes": ["A", "A", "B", "A"]},
            {"codes": ["A", "A", "B", "A", " x "]},
            {"codes": "AABAX"},
            {"case_sha256": ""},
            {"repeats": 2},
        ):
            with self.assertRaises(ValueError):
                replay_decision(case, {**result, **change})
        for key in ("id", "question", "expected", "text", "choices"):
            new = deepcopy(case)
            if key == "expected":
                reverse_key(new)
            elif key == "text":
                new["arms"][0]["text"] += " Extra."
            elif key == "choices":
                new["choices"]["B"] += " 2"
            else:
                new[key] += "2"
            with self.assertRaises(ValueError):
                replay_decision(new, result)

    def test_invalid_plan_makes_no_calls(self):
        judge = Mock()
        for repeats in (0, -1, True, 1.1, 100_000):
            with self.assertRaises(ValueError):
                test_decision(example(), judge, repeats=repeats)
        for key, value in (
            ("extra", "x"),
            ("id", "bad id"),
            ("question", "\udfff"),
            ("choices", {}),
            ("arms", []),
        ):
            with self.assertRaises(ValueError):
                test_decision({**example(), key: value}, judge)
        for index, key, value in (
            (0, "expected", "X"),
            (1, "expected", "B"),
            (2, "expected", "A"),
            (3, "expected", "B"),
            (4, "expected", "A"),
            (4, "id", "full"),
            (2, "extra", "unused"),
            (4, "text", " "),
            (4, "text", example()["arms"][0]["text"]),
        ):
            case = example()
            case["arms"][index][key] = value
            with self.assertRaises(ValueError):
                test_decision(case, judge)
        case = example()
        case["choices"]["B"] = case["choices"]["A"]
        with self.assertRaises(ValueError):
            test_decision(case, judge)
        judge.assert_not_called()

    def test_callback_cannot_change_the_remaining_plan(self):
        case = example()
        prompts = plan_decision(case)
        received = []

        def mutate(request):
            received.append(request)
            case.clear()
            return "A"

        result = test_decision(case, mutate)
        self.assertEqual(received, prompts)
        self.assertEqual(result["correct"], 3)
        self.assertEqual(replay_decision(example(), result), result)
        judge = Mock(side_effect=ValueError("provider failed"))
        with self.assertRaisesRegex(ValueError, "provider failed"):
            test_decision(example(), judge)
        judge.assert_called_once()
