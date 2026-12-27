"""Check reverse evidence tracing using only simulated model votes."""

import json
import unittest
from copy import deepcopy
from unittest.mock import Mock, call

from contributionbench.ideas import plan_ideas
from contributionbench.uptake import plan_uptake, trace_uptake


def checklist():
    return [
        {"id": "destination", "text": "Mina reaches the island.", "weight": 4},
        {"id": "weather", "text": "It rains during the crossing.", "weight": 2},
        {"id": "cargo", "text": "Mina carries a letter."},
        {"id": "time", "text": "Mina travels at dawn.", "weight": 3},
    ]


DRAFT = (
    "Mina landed on the island.\r\nNo rain fell during the crossing. The sky was pale."
)


class UptakeTests(unittest.TestCase):
    def test_draft_is_the_evidence_and_priorities_are_local(self):
        ideas = checklist()
        requests = plan_uptake(ideas, DRAFT)
        self.assertEqual(requests, plan_ideas(DRAFT, [i["text"] for i in ideas]))
        other = deepcopy(ideas)
        other[0].update(id="harbor", weight=0.5)
        self.assertEqual(requests, plan_uptake(other, DRAFT))
        first = Mock(return_value="1 A 1\n2 B 2\n3 C -\n4 A 3")
        second = Mock(return_value="4 P -\n3 P -\n2 S 2\n1 R 1")
        result = trace_uptake(ideas, DRAFT, first, reviewer=second)
        first.assert_called_once_with(requests[0])
        second.assert_called_once_with(requests[1])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(result["requests"], 2)
        self.assertEqual(
            result["counts"], {"kept": 1, "reversed": 1, "untraced": 1, "uncertain": 1}
        )
        self.assertEqual(
            result["weighted_shares"],
            {"kept": 0.4, "reversed": 0.2, "untraced": 0.1, "uncertain": 0.3},
        )
        self.assertEqual(result["supported_share"], 0.4)
        self.assertEqual(result["sensitivity"], [0.4, 0.7])
        self.assertEqual("".join(row["text"] for row in result["passages"]), DRAFT)
        rows = result["ideas"]
        self.assertEqual([i["id"] for i in rows], [i["id"] for i in ideas])
        self.assertEqual(
            [i["status"] for i in rows], ["kept", "reversed", "untraced", "uncertain"]
        )
        self.assertEqual([i["passages"] for i in rows], [[1], [2], [], []])
        self.assertEqual(rows[2]["weight"], 1)
        self.assertEqual(rows[3]["reason"], "status_disagreement")
        self.assertEqual(rows[3]["reviews"][0], {"status": "supported", "sources": [3]})

    def test_same_status_different_passages_and_bad_output_remain_uncertain(self):
        predictor = Mock(side_effect=["1 A 1\n2 B 4", "1 R 2\n2 S 2"])
        result = trace_uptake(checklist()[:2], DRAFT, predictor)
        self.assertEqual(result["counts"]["uncertain"], 2)
        self.assertEqual(result["sensitivity"], [0, 1])
        first, second = result["ideas"]
        self.assertEqual(first["reason"], "source_disagreement")
        self.assertEqual(second["reason"], "invalid_review")
        self.assertEqual(first["passages"], [])
        self.assertIsNone(second["reviews"][0])

    def test_batches_preserve_ids_and_snapshot_inputs(self):
        ideas = checklist()
        requests = plan_uptake(ideas, DRAFT, batch_size=2)
        outputs = iter(["1 A 1\n2 B 2", "1 R 1\n2 S 2", "3 C -\n4 D -", "3 P -\n4 Q -"])

        def mutate(_):
            ideas.clear()
            return next(outputs)

        judge = Mock(side_effect=mutate)
        result = trace_uptake(ideas, DRAFT, judge, batch_size=2)
        self.assertEqual(judge.call_args_list, [call(q) for q in requests])
        self.assertEqual(result["ideas"][-1]["id"], "time")
        self.assertEqual(result["ideas"][-1]["reason"], "abstention")
        self.assertEqual(result["sensitivity"], [0.4, 0.7])
        self.assertEqual(result["requests"], 4)

    def test_extreme_weights_keep_shares_finite(self):
        for w in (1e308, 5e-324, 0.1):
            items = checklist()[:2]
            for item in items:
                item["weight"] = w
            judge = Mock(side_effect=["1 A 1\n2 B 2", "1 R 1\n2 S 2"])
            result = trace_uptake(items, DRAFT, judge)
            self.assertEqual(result["sensitivity"], [0.5, 0.5])
            json.dumps(result, allow_nan=False)

    def test_invalid_inputs_rejected_before_any_calls(self):
        judge = Mock()
        cases = [[], None, ["text"], [{"id": "only"}], checklist() * 17]
        for w in [False, 0, -2, "1", None, float("inf"), float("nan"), 10**1000]:
            cases.append([{"id": "cargo", "text": "A letter.", "weight": w}])
        for change in [
            {"id": "bad id"},
            {"id": "destination"},
            {"text": " "},
            {"text": " Mina reaches the island. "},
            {"text": "\0"},
            {"text": "z" * 20_000},
            {"extra": "metadata"},
        ]:
            items = checklist()
            items[1].update(change)
            cases.append(items)
        for ideas in cases:
            with self.assertRaises(ValueError):
                plan_uptake(ideas, DRAFT)
            with self.assertRaises(ValueError):
                trace_uptake(ideas, DRAFT, judge)
        with self.assertRaises(ValueError):
            trace_uptake(checklist(), "", judge)
        with self.assertRaises(ValueError):
            trace_uptake(checklist(), DRAFT, judge, batch_size=0)
        judge.assert_not_called()
