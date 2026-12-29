"""Post-hoc shortcuts in frozen examples. Neither predictor sees an answer key."""

import json
import re
import unittest

from contributionbench.history import replay_history
from examples.ideas import design
from examples.updates import history


def booking_shortcut(request):
    """Use only the visible group counts, original card and requested output type."""
    task = json.loads(request)
    brief = " ".join(row["text"] for row in task["history"] if row["role"] == "user")
    latest = int(re.findall(r"\b(\d+) groups\b", brief)[-1])
    hall = "A" if latest % 3 == 0 else "B"
    if "gate" not in task["instruction"]:
        return hall
    initial = re.findall(r"The card is (blue|green)\.", brief)[0]
    return {"blue": {"A": "R", "B": "S"}, "green": {"A": "S", "B": "R"}}[initial][hall]


def filing_shortcut(claim):
    """Look for filing vocabulary in the claim alone, without any source facts."""
    return bool(re.search(r"\b(folder|seal|filing)\b", claim, re.IGNORECASE))


class RecordedShortcutTests(unittest.TestCase):
    def test_visible_count_and_initial_card_recover_all_halls_and_gates(self):
        branches = 0
        for case in history.cases():
            result = replay_history(case["events"], "edit", booking_shortcut)
            for arm in ("full", "omitted"):
                replies = [r["text"] for r in result[arm] if r["role"] == "assistant"]
                self.assertEqual("".join(replies[-2:]), case[arm], (case["id"], arm))
                branches += 1
        self.assertEqual(branches, 96)

    def test_claim_words_single_out_the_untraced_item_in_every_triple(self):
        triples = 0
        for case in design.cases():
            _, claims = design.idea_input(case)
            flags = [filing_shortcut(text) for text in claims]
            expected = [
                case["claims"][index]["expected"] == "untraced"
                for index in case["order"]
            ]
            self.assertEqual(len(flags), 3)
            self.assertEqual(sum(flags), 1)
            self.assertEqual(flags, expected, case["id"])
            triples += 1
        self.assertEqual(triples, 96)
