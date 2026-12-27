"""Offline paired comparisons, holdout isolation and bounded selection."""

import json
import math
import unittest
from collections import Counter
from copy import deepcopy
from itertools import product
from threading import Barrier, Lock
from unittest.mock import Mock

from contributionbench.suite import grade, optimize, plan_masks, validate_cases


def _case(name, split="dev", **extra):
    return {
        "id": name,
        "split": split,
        "input": "private-input-" + name,
        "expected": {"route": "private-answer", "code": "R7"},
        **extra,
    }


def _two():
    return [_case("a"), _case("b", "verify")]


def _score(route=1, code=1):
    return {"code": code, "route": route}  # Independent of evaluator key order.


class SuiteInputTests(unittest.TestCase):
    def test_grade_trims_preserving_order_and_fails_wrong_line_count(self):
        expected = {"route": " Van ", "code": "R7"}
        self.assertEqual(grade(" \r\n Van\r\n R7 \n", expected), _score())
        self.assertEqual(grade("van\nR7", expected), _score(0, 1))
        for answer in ["", "Van", "Van\n\nR7", "Van\nR7\nextra", "R7\nVan"]:
            self.assertEqual(grade(answer, expected), _score(0, 0))
        with self.assertRaises(TypeError):
            grade(None, expected)

    def test_validation_before_evaluation(self):
        reference = _case("a")
        verify = _case("b", "verify")
        invalid = [
            None,
            [],
            [reference],
            [verify],
            [reference, {**verify, "input": "  " + reference["input"] + "\n"}],
            [reference, {**verify, "id": "a"}],
            [reference, {**verify, "id": "!"}],
            [reference, {**verify, "split": "test"}],
            [reference, {**verify, "input": "\x00"}],
            [reference, {**verify, "other": 0}],
            [reference, {**verify, "expected": {"code": "R7", "route": "Van"}}],
            [reference, {**verify, "expected": {"route": "Van"}}],
            [reference, {**verify, "expected": {}}],
            [reference, {**verify, "expected": None}],
            [reference, {"id": "b"}],
        ]
        for bad in [[], " ", "Van\n", "Van\nBike", 1]:
            invalid.append(
                [reference, {**verify, "expected": {"route": bad, "code": "R7"}}]
            )
        for bad in ["route", ["route", "route"], ["other"], [[]], None]:
            invalid.append([reference, {**verify, "protected": bad}])
        evaluate = Mock()
        for cases in invalid:
            with self.subTest(cases=cases), self.assertRaises(ValueError):
                optimize(["a"], cases, evaluate)
        evaluate.assert_not_called()
        validate_cases([reference, {**verify, "protected": []}])

    def test_mask_plan_exhaustive_bounded_and_distinct(self):
        for n in range(1, 7):
            expected = {"".join(bits) for bits in product("01", repeat=n)}
            for budget in range(n + 1, 2**n + 2):
                masks = plan_masks(n, max_masks=budget)
                self.assertEqual(masks[0], "1" * n)
                self.assertEqual(len(set(masks)), min(budget, 2**n))
                self.assertEqual(len(masks), len(set(masks)))
                self.assertEqual(sum(m.count("0") == 1 for m in masks), n)
                if budget >= 2**n:
                    self.assertEqual(set(masks), expected)
        self.assertEqual(
            plan_masks(4, max_masks=7),
            ["1111", "0111", "1011", "1101", "1110", "0000", "0011"],
        )
        self.assertEqual(len(plan_masks(128, max_masks=132)), 132)
        for n, budget in [(0, 1), (129, 200), (3, 3), (3, 6.5), (True, 3), (1, 65537)]:
            with self.assertRaises(ValueError):
                plan_masks(n, max_masks=budget)

    def test_invalid_parameters_and_budget_make_no_calls(self):
        evaluate = Mock()
        invalid = {
            "max_drop": [True, -0.01, 1.1, math.nan, math.inf, "1"],
            "workers": [0, True, 33, 1.0],
            "repeats": [True, 0, -1, 1.5, 65536],
            "costs": [
                {"1": 1},
                {"0": True, "1": 2},
                {"0": -1, "1": 2},
                {"0": 2**63, "1": 2},
                [],
            ],
            "on_freeze": [1],
        }
        for key, options in invalid.items():
            for value in options:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    optimize(["f"], _two(), evaluate, **{key: value})
        for fields in [[], ["a", "a"], ["bad!"], ["a"] * 129]:
            with self.assertRaises(ValueError):
                optimize(fields, _two(), evaluate)
        with self.assertRaisesRegex(ValueError, "check values"):
            cases = [
                {**c, "expected": {f"c{i}": "X" for i in range(30)}} for c in _two()
            ]
            optimize(["f"], cases, evaluate, repeats=10_000)
        evaluate.assert_not_called()

    def test_bad_evaluation_or_freeze_aborts_before_verify(self):
        for invalid in [
            None,
            [],
            {},
            {"route": 1},
            _score(0.5),
            _score("1"),
            _score(2),
            _score(math.nan),
        ]:
            hook = Mock()
            with self.assertRaises(ValueError):
                optimize(["f"], _two(), Mock(return_value=invalid), on_freeze=hook)
            hook.assert_not_called()
        evaluate = Mock(return_value=_score())
        with self.assertRaisesRegex(RuntimeError, "freeze"):
            optimize(
                ["f"],
                _two(),
                evaluate,
                on_freeze=Mock(side_effect=RuntimeError("freeze")),
            )
        self.assertEqual(evaluate.call_count, 2)
        self.assertTrue(
            all(c.args[0]["split"] == "dev" for c in evaluate.call_args_list)
        )

    def test_depleted_evaluator_never_advances_to_verification(self):
        for workers in (1, 2):
            callback = Mock(side_effect=StopIteration("private-data"))
            hook = Mock()
            with self.assertRaisesRegex(ValueError, "out of observations") as caught:
                optimize(["f"], _two(), callback, workers=workers, on_freeze=hook)
            self.assertNotIn("private-data", str(caught.exception))
            hook.assert_not_called()
            self.assertTrue(
                all(call.args[0]["split"] == "dev" for call in callback.call_args_list)
            )


class SuiteSelectionTests(unittest.TestCase):
    def test_rejected_frozen_choice_is_never_retuned(self):
        events = []

        def evaluate(case, mask, repeat):
            events.append((case["id"], mask, repeat))
            if case["split"] == "dev":
                return _score(mask != "00")
            # A different single omission would pass verification.
            return _score(mask != "01")

        result = optimize(
            ("long", "short"),
            list(reversed(_two())),
            evaluate,
            repeats=2,
            costs={"11": 20, "10": 17, "01": 10, "00": 7},
            on_freeze=events.append,
        )
        self.assertEqual(
            events[:8], [("a", m, r) for r in (1, 2) for m in plan_masks(2)]
        )
        self.assertEqual(events[8], "01")
        self.assertEqual(
            events[9:], [("b", m, r) for r in (1, 2) for m in ("11", "01")]
        )
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["evaluations"], 12)
        self.assertEqual(result["keep"], ["short"])
        self.assertEqual(result["drop"], ["long"])
        self.assertEqual(result["mask"], "01")
        self.assertEqual(result["selected_cost"], 10)
        self.assertEqual(result["full_cost"], 20)
        self.assertEqual(
            result["verify"]["protected_failures"],
            [{"case": "b", "check": "route", "repeat": r} for r in (1, 2)],
        )
        self.assertTrue(result["complete"])
        self.assertEqual([x["mask"] for x in result["interactions"]], ["00"])
        encoded = json.dumps(result, allow_nan=False)
        for hidden in ["private-input", "private-answer", "R7"]:
            self.assertNotIn(hidden, encoded)

    def test_protected_loss_rejects_even_if_average_improves(self):
        cases = _two() + [_case("c", "verify")]

        def evaluate(case, mask, repeat):
            if case["split"] == "dev":
                return _score()
            if case["id"] == "b":
                return _score(mask == "1")
            return _score(mask == "0", mask == "0")

        result = optimize(["f"], cases, evaluate, max_drop=1)
        report = result["verify"]
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(report["delta"], 0.25)
        self.assertEqual(report["regressed"], ["b"])
        self.assertEqual(report["cases"][0]["lost"], [{"check": "route", "repeat": 1}])
        self.assertEqual(len(report["cases"][1]["gained"]), 2)
        self.assertEqual(report["ci95"], [-0.5, 1.0])
        self.assertIsNone(result["dev"]["ci95"])
        cases[1]["protected"] = ["code"]
        soft = optimize(["f"], cases, evaluate)
        self.assertEqual(soft["status"], "verified")
        self.assertEqual(soft["verify"]["regressed"], ["b"])
        self.assertEqual(soft["verify"]["protected_failures"], [])
        self.assertEqual(soft["verify"]["cases"][0]["lost"], report["cases"][0]["lost"])

    def test_failed_dev_choices_return_unchanged_and_run_full_once(self):
        hook = Mock()
        result = optimize(
            ["a", "b"], _two(), lambda c, m, r: _score(m == "11"), on_freeze=hook
        )
        hook.assert_called_once_with("11")
        self.assertEqual(result["status"], "unchanged")
        self.assertEqual(result["evaluations"], 5)
        self.assertEqual(result["drop"], [])
        self.assertEqual(result["interactions"], [])
        self.assertEqual(result["verify"]["score"], result["verify"]["full_score"])

    def test_exact_tolerance_boundary_and_repeat_disagreement(self):
        cases = [{**c, "protected": []} for c in _two()]

        def evaluate(case, mask, repeat):
            return _score(mask == "1" or repeat != 2)

        at = optimize(["f"], cases, evaluate, repeats=5, max_drop=0.1)
        self.assertEqual(at["status"], "verified")
        self.assertEqual(at["dev"]["unstable"], ["a"])
        self.assertEqual(at["dev"]["delta"], -0.1)
        self.assertIsNone(at["verify"]["ci95"])
        below = optimize(
            ["f"], cases, evaluate, repeats=5, max_drop=math.nextafter(0.1, 0)
        )
        self.assertEqual(below["status"], "unchanged")

    def test_paired_checks_detect_swaps_at_identical_means(self):
        def evaluate(case, mask, repeat):
            swapped = case["split"] == "verify" and mask == "0"
            route = (repeat == 1) != swapped
            return _score(route, not route)

        result = optimize(["f"], _two(), evaluate, repeats=2)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["verify"]["regressed"], [])
        self.assertEqual(result["verify"]["unstable"], ["b"])
        self.assertEqual(
            result["verify"]["protected_failures"],
            [
                {"case": "b", "check": "route", "repeat": 1},
                {"case": "b", "check": "code", "repeat": 2},
            ],
        )

    def test_ties_and_incomplete_search(self):
        def grade_mask(case, mask, repeat):
            return _score(mask != "00", mask in ("01", "10"))

        result = optimize(["a", "b"], _two(), grade_mask, max_masks=3)
        self.assertEqual(result["mask"], "01")
        self.assertFalse(result["complete"])
        self.assertEqual(result["tested"], 3)
        self.assertEqual(result["status"], "verified")
        costs = dict.fromkeys(plan_masks(2), 4)
        better = optimize(["a", "b"], _two(), grade_mask, costs=costs)
        self.assertEqual(better["mask"], "01")
        tied = optimize(["a", "b"], _two(), lambda *args: _score(), costs=costs)
        self.assertEqual(tied["mask"], "11")

    def test_mutating_callback_cannot_change_policy_or_reuse_result_buffers(self):
        cases = _two()
        fields = ["f"]
        costs = {"0": 1, "1": 2}
        snapshot = deepcopy(cases)
        buffer = {}

        def evaluate(case, mask, repeat):
            self.assertTrue(case["protected"])
            case["protected"].clear()
            case["expected"].clear()
            costs.clear()
            fields.clear()
            buffer.update(_score(mask == "1"))
            return buffer

        result = optimize(fields, cases, evaluate, costs=costs, max_drop=1)
        self.assertEqual(cases, snapshot)
        self.assertEqual(result["fields"], ["f"])
        self.assertEqual(result["status"], "unchanged")

    def test_parallel_callbacks_barrier_and_reproducible_case_intervals(self):
        lock = Lock()
        barrier = Barrier(2, timeout=5)
        events = []
        cases = [*_two(), _case("c"), _case("d", "verify")]

        def score(case, mask, repeat):
            return _score(mask == "0" or case["id"] in ("a", "b"), repeat % 2)

        def parallel(case, mask, repeat):
            barrier.wait()
            with lock:
                events.append((case["id"], mask, repeat))
            return score(case, mask, repeat)

        result = optimize(
            ["f"], cases, parallel, repeats=3, workers=2, on_freeze=events.append
        )
        self.assertEqual(events[12], "0")
        for ids, observed in [("ac", events[:12]), ("bd", events[13:])]:
            expected = product(ids, ["1", "0"], (1, 2, 3))
            self.assertEqual(Counter(observed), Counter(expected))
        self.assertEqual(result, optimize(["f"], cases, score, repeats=3))
        self.assertEqual(result["verify"]["ci95"], [0, 0.5])
