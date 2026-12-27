"""A five-arm decision with scripted observations only."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, call

from contributionbench.counterfactual import (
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
