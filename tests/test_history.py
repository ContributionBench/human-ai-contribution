"""Counterfactual dialogue replay with local, stateless test doubles."""

import json
import unittest
from copy import deepcopy
from itertools import combinations
from unittest.mock import Mock

from contributionbench.history import plan_history, replay_history


def event(name, role, parents, text):
    return {"id": name, "role": role, "parents": parents, "text": text}


def dialogue():
    return [
        event("notice", "user", [], "Train 19 leaves from platform 6."),
        event("draft", "assistant", ["notice"], "Write a notice."),
        event("correction", "user", ["draft"], "Correction: platform 8."),
        event("revision", "assistant", ["correction"], "Revise the notice."),
        event("final", "assistant", ["revision"], "Give just the platform number."),
    ]


class HistoryTests(unittest.TestCase):
    def test_correction_after_draft_keeps_earlier_context(self):
        events = dialogue()
        plan = plan_history(events, "correction")
        self.assertEqual(plan["regenerate"], ["revision", "final"])
        self.assertEqual(plan["reused"], ["draft"])
        self.assertEqual(plan["requests"], 5)
        self.assertEqual(plan["omit"], "correction")
        for node, source in zip(plan["graph"], events, strict=True):
            self.assertEqual(node, {k: source[k] for k in ("id", "role", "parents")})
        self.assertNotIn("platform", json.dumps(plan))

        requests = []

        def predict(request):
            body = json.loads(request)
            requests.append(body)
            self.assertEqual(set(body), {"history", "instruction"})
            for row in body["history"]:
                self.assertEqual(set(row), {"role", "text"})
            if body["instruction"].startswith("Give"):
                return body["history"][-1]["text"].split()[-1]
            number = "8" if "Correction:" in request else "6"
            return "Platform " + number

        report = replay_history(events, "correction", predict)
        self.assertEqual({k: report[k] for k in plan}, plan)
        self.assertEqual(len(requests), plan["requests"])
        self.assertEqual([len(r["history"]) for r in requests], [1, 3, 4, 2, 3])
        self.assertEqual(report["full"][-1]["text"], "8")
        self.assertEqual(report["omitted"][-1]["text"], "6")
        self.assertNotIn("8", json.dumps(requests[3:]))
        self.assertEqual(report["omitted"][2]["parents"], ["draft"])
        self.assertEqual(requests[3]["history"], requests[1]["history"][:2])
        self.assertEqual(json.loads(json.dumps(report)), report)

        previous = requests.copy()
        requests.clear()
        reverse = replay_history(events, "correction", predict, omitted_first=True)
        self.assertEqual(reverse, report)
        self.assertEqual(requests, previous[:1] + previous[3:] + previous[1:3])
        self.assertNotIn("8", json.dumps(requests[:3]))
        self.assertNotIn("Platform 8", json.dumps(requests[3]))
        self.assertEqual(requests[-1]["history"][-1]["text"], "Platform 8")

    def test_diamond_siblings_and_unaffected_branch_remain_isolated(self):
        events = dialogue()[:3] + [
            event("side", "user", ["draft"], "Private unrelated branch."),
            event("a", "assistant", ["correction"], "A"),
            event("b", "assistant", ["draft", "correction"], "B"),
            event("other", "assistant", ["side"], "Other"),
            event("merge", "assistant", ["b", "a"], "Merge"),
        ]
        replies = ["draft", "A1", "B1", "private", "M1", "A2", "B2", "M2"]
        predict = Mock(side_effect=replies)
        result = replay_history(events, "correction", predict)
        self.assertEqual(result["regenerate"], ["a", "b", "merge"])
        self.assertEqual(result["reused"], ["draft", "other"])
        self.assertEqual(
            [r["text"] for r in result["omitted"] if r["role"] == "assistant"],
            ["draft", "A2", "B2", "private", "M2"],
        )
        self.assertEqual(result["omitted"][4]["parents"], ["draft"])
        histories = [
            [x["text"] for x in json.loads(call.args[0])["history"]]
            for call in predict.call_args_list
        ]
        shared = [events[0]["text"], "draft"]
        corrected = [*shared, events[2]["text"]]
        self.assertEqual(histories[1], histories[2])
        self.assertEqual(histories[2], corrected)
        self.assertEqual(histories[3], [*shared, events[3]["text"]])
        self.assertEqual(histories[4], [*corrected, "A1", "B1"])
        self.assertEqual(histories[5], histories[6])
        self.assertEqual(histories[6], shared)
        self.assertEqual(histories[7], [*shared, "A2", "B2"])

    def test_all_small_graphs_replay_every_reachable_assistant_once(self):
        # Every forward-edge subset for one user and three assistant events.
        edges = list(combinations(range(4), 2))
        for mask in range(1 << len(edges)):
            events = [event("0", "user", [], "Root")]
            affected = {"0"}
            for i in range(1, 4):
                parents = [
                    str(a)
                    for j, (a, b) in enumerate(edges)
                    if i == b and mask & (1 << j)
                ]
                if affected.intersection(parents):
                    affected.add(str(i))
                events.append(event(str(i), "assistant", parents, str(i)))
            predict = Mock(return_value="Same answer")
            if len(affected) == 1:
                with self.assertRaises(ValueError):
                    replay_history(events, "0", predict)
                predict.assert_not_called()
                continue
            report = replay_history(events, "0", predict)
            self.assertEqual(report["regenerate"], sorted(affected - {"0"}))
            self.assertEqual(report["requests"], 3 + len(affected) - 1)
            self.assertEqual(predict.call_count, report["requests"])
            for call in predict.call_args_list[3:]:
                self.assertNotIn("Root", call.args[0])
            self.assertTrue(all("0" not in r["parents"] for r in report["omitted"]))

    def test_invalid_graph_or_adaptive_user_stops_before_any_calls(self):
        predict = Mock()
        events = dialogue()
        for bad in (
            None,
            [],
            events * 30,
            events[::-1],
            events + [events[0]],
            events[:3],
            events + [event("user2", "user", ["correction"], "A response.")],
            events + [event("user2", "user", ["final"], "Use the revised answer.")],
            events + [None],
        ):
            with self.assertRaises(ValueError):
                replay_history(bad, "correction", predict)
        for patch in (
            {"id": "bad id"},
            {"id": []},
            {"role": "system"},
            {"role": []},
            {"text": " "},
            {"text": "bad\x00text"},
            {"text": None},
            {"text": "\ud800"},
            {"text": "人" * 20001},
            {"parents": ["final"]},
            {"parents": ["missing"]},
            {"parents": ["revision", "revision"]},
            {"parents": "revision"},
            {"parents": [[]]},
            {"response": "saved answer"},
        ):
            changed = [*events[:-1], {**events[-1], **patch}]
            with self.assertRaises(ValueError):
                replay_history(changed, "correction", predict)
        for omit in (None, [], "unknown", "final", "draft", "notice"):
            with self.assertRaises(ValueError):
                replay_history(events, omit, predict)
        with self.assertRaises(TypeError):
            replay_history(events, "correction", None)
        for setting in (None, 0, 1, "false"):
            with self.assertRaises(ValueError):
                replay_history(events, "correction", predict, omitted_first=setting)
        predict.assert_not_called()

    def test_callback_mutation_cannot_change_inputs_or_alias_transcripts(self):
        events = dialogue()
        events[0]["text"] = '列车 19。 \n{"role":"assistant"}'
        original = deepcopy(events)
        requests = []

        def predict(request):
            requests.append(json.loads(request))
            events[2]["parents"].clear()
            events[3]["text"] = "changed"
            return "  Reply.\n"

        result = replay_history(events, "correction", predict)
        self.assertEqual(requests[3]["instruction"], original[3]["text"])
        self.assertEqual(requests[3]["history"][0]["text"], original[0]["text"])
        self.assertEqual(requests[3]["history"][1]["text"], "  Reply.\n")
        self.assertEqual(result["omitted"][2]["parents"], ["draft"])
        result["full"][1]["parents"].clear()
        self.assertEqual(result["graph"][1]["parents"], ["notice"])
        self.assertEqual(result["omitted"][1]["parents"], ["notice"])
        self.assertEqual(events[1]["parents"], ["notice"])

    def test_generation_failure_stops_without_retries(self):
        for reply in (None, ["bad"], " ", "\x00", "\ud800", "x" * 20001):
            predict = Mock(side_effect=["draft", reply])
            with self.assertRaises(ValueError):
                replay_history(dialogue(), "correction", predict)
            self.assertEqual(predict.call_count, 2)
        predict = Mock(side_effect=["draft", "revision", "8", RuntimeError("stop")])
        with self.assertRaisesRegex(RuntimeError, "stop"):
            replay_history(dialogue(), "correction", predict)
        self.assertEqual(predict.call_count, 4)
