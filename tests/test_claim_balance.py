"""Rendered-input controls for the matched cases and the original filing panel."""

import json
import re
import unittest
from collections import Counter
from fractions import Fraction

from examples.claim_pairs import evaluate, triples
from examples.ideas import design, replay, shortcuts


def rank_only(request, codes):
    """Exploit the three-of-six constraint without seeing the numeric cutoff."""
    payload = json.loads(request.splitlines()[-1])
    (claim,) = payload["claims"]
    person, outcome = claim["text"].split("'s application is ")
    reports = {}
    for source in payload["sources"]:
        text = source["text"]
        if text.startswith("Using only"):
            rule_id = source["id"]
            rule = re.sub(r"\d+", "#", text)
        elif text.startswith("Office assignments"):
            mapping_id = source["id"]
            target = re.search(rf"\b{re.escape(person)} to (\w+)", text)[1]
        else:
            values = tuple(map(int, re.findall(r"\d+", text)))
            reports[text.split()[1]] = source["id"], values

    def priority(a, b):
        if "percent" in rule:
            return Fraction(a, a + b)
        if "difference" in rule:
            return abs(a - b)
        if "remainder" in rule:
            return a % b
        if "product" in rule:
            return -a * b
        if "sum" in rule:
            return -(a + b)
        raise AssertionError("Unexpected office rule")

    ranked = sorted(
        (priority(a, b), office)
        for office, (_, (a, left, right)) in reports.items()
        for b in (left, right)
    )
    if ranked[2][0] == ranked[3][0]:
        raise AssertionError("A tie at the median invalidates the rank shortcut")
    passes = sum(office == target for _, office in ranked[-3:])
    if passes == 1:
        return f"1 {codes[2]} -"
    agrees = (passes == 2) == (outcome == "approved.")
    refs = sorted((rule_id, mapping_id, reports[target][0]))
    return f"1 {codes[0 if agrees else 1]} " + ",".join(map(str, refs))


def rank_scores(split, variation):
    return evaluate(
        split,
        lambda request: rank_only(request, "ABC"),
        reviewer=lambda request: rank_only(request, "RSP"),
        variation=variation,
    )["overall"]


class ClaimBalanceTests(unittest.TestCase):
    def test_rank_without_cutoff_passes_assignment_triples(self):
        for split, count in (("dev", 48), ("test", 72)):
            result = rank_scores(split, variation="assignment")
            self.assertEqual(result["strict_triples"], count)
            self.assertEqual(result["status_correct"], 3 * count)
            self.assertEqual(result["exact_evidence"], 2 * count)

    def test_rank_without_cutoff_fails_threshold_triples(self):
        for split, count in (("dev", 48), ("test", 72)):
            result = rank_scores(split, variation="threshold")
            self.assertEqual(result["worlds"], 3 * count)
            self.assertEqual(result["strict_triples"], 0)
            self.assertEqual(result["status_correct"], count)
            self.assertEqual(result["exact_evidence"], 0)

    def test_shared_record_and_fixed_inputs_when_cutoff_is_hidden(self):
        for split in ("dev", "test"):
            original = triples(split, variation="assignment")
            changed = triples(split, variation="threshold")
            for assignment, threshold in zip(original, changed, strict=True):
                shared = [world for world in threshold if world in assignment]
                self.assertEqual([w["status"] for w in shared], ["untraced"])
                self.assertEqual(len({w["claim"] for w in threshold}), 1)
                self.assertEqual(len({len(w["prompt"]) for w in threshold}), 1)
                # Hide only the rule's cutoff, retaining all office readings.
                masked = {
                    re.sub(r"(Using only[^.]*?)\d+", r"\1#", w["prompt"])
                    for w in threshold
                }
                self.assertEqual(len(masked), 1)
                self.assertEqual(len({w["prompt"] for w in threshold}), 3)

    def test_archived_order_lookup_against_displayed_votes(self):
        # Compare in display order, independently of the archive's inverse
        # permutation. Only the first six triples per family train the lookup.
        training = {}
        held_out = {}
        for case in design.cases():
            texts = design.idea_input(case)[1]
            statuses = tuple(case["claims"][i]["expected"] for i in case["order"])
            key = shortcuts._claim_key(texts)
            if int(case["id"].split("-")[-1]) <= 6:
                training[key] = statuses
                continue
            self.assertEqual(training[key], statuses)
            held_out[case["id"]] = training[key]
        self.assertEqual((len(training), len(held_out)), (48, 48))
        totals = Counter()
        for model, cid, kind, reply, *_ in replay.data("observations.json"):
            if cid not in held_out or kind not in ("review0", "review1"):
                continue
            codes = "ABC" if kind == "review0" else "RSP"
            mapping = dict(zip(("supported", "contradicted", "untraced"), codes))
            for line in reply.splitlines():
                number, code, _ = line.split()
                expected = mapping[held_out[cid][int(number) - 1]]
                totals[model, kind] += int(code == expected)
        # Matching a blind predictor does not show how a model chose its labels.
        matches = [
            (totals[model, "review0"], totals[model, "review1"])
            for model in design.MODELS
        ]
        self.assertEqual(matches, [(127, 134), (139, 139), (144, 144), (144, 144)])
        permuted = shortcuts.claim_order_control()["all_orders"]
        self.assertEqual((permuted["grounded"], permuted["needs_citation"]), (192, 576))
