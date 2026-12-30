"""Check the displayed records and the real two-guide path without any model."""

import json
import re
import unittest
from collections import Counter, defaultdict
from fractions import Fraction

from examples.claim_pairs import FAMILIES, evaluate, triples
from examples.claim_pairs.__main__ import control


def solve(claim, sources):
    """Recover the decision from the rendered text, ignoring generator metadata."""
    person, result = claim.split("'s application is ")
    (mapping,) = [s for s in sources if s.startswith("Office assignments")]
    chosen = re.search(person + r" to (\w+)", mapping).group(1)
    (readings,) = [s for s in sources if s.startswith(f"At {chosen} ")]
    (rule,) = [s for s in sources if s.startswith("Using only")]
    a, b, c = map(int, re.findall(r"\d+", readings))
    k = int(re.search(r"\d+", rule).group())

    def approve(value):
        if "percent" in rule:
            return Fraction(a, a + value) >= Fraction(k, 100)
        if "product" in rule:
            return a <= k // value
        if "remainder" in rule:
            return a - value * (a // value) >= k
        if "difference" in rule:
            return max(a, value) >= min(a, value) + k
        assert "sum" in rule
        return a <= k - value

    if approve(b) != approve(c):
        return "untraced", []
    refs = sorted(sources.index(s) + 1 for s in (mapping, rule, readings))
    truth = approve(b) == (result == "approved.")
    return ("supported" if truth else "contradicted"), refs


def oracle(request, codes, extra=False):
    data = json.loads(request.splitlines()[-1])
    assert set(data) == {"sources", "claims"}
    (claim,) = data["claims"]
    assert claim["id"] == 1 and set(claim) == {"id", "text"}
    sources = [s["text"].strip() for s in data["sources"]]
    status, refs = solve(claim["text"], sources)
    if extra and refs:
        refs = [1, 2, 3, 4, 5]
    code = dict(zip(("supported", "contradicted", "untraced"), codes))[status]
    return f"1 {code} " + (",".join(map(str, refs)) or "-")


class ClaimPairTests(unittest.TestCase):
    def test_balance_and_invariance(self):
        self.assertTrue(set(FAMILIES["dev"]).isdisjoint(FAMILIES["test"]))
        dev = {group[0]["claim"] for group in triples("dev")}
        self.assertTrue(dev.isdisjoint(group[0]["claim"] for group in triples("test")))
        for split, n in (("dev", 48), ("test", 72)):
            groups = list(triples(split))
            self.assertEqual(len(groups), n)
            self.assertEqual(groups, list(triples(split)))
            seen, assignments = set(), defaultdict(Counter)
            for worlds in groups:
                self.assertEqual(len(worlds), 3)
                self.assertEqual(len({w["claim"] for w in worlds}), 1)
                self.assertEqual(len({len(w["prompt"]) for w in worlds}), 1)
                self.assertEqual(
                    {w["status"] for w in worlds},
                    {"supported", "contradicted", "untraced"},
                )
                lines = [w["prompt"].split(". ") for w in worlds]
                self.assertEqual(sum(len(set(col)) > 1 for col in zip(*lines)), 1)
                for w in worlds:
                    self.assertEqual(
                        Counter(w["prompt"].split()), Counter(worlds[0]["prompt"].split())
                    )
                    seen.add((w["prompt"], w["claim"]))
                    assignment = re.search(r"Office assignments[^.]+", w["prompt"])[0]
                    assignments[w["family"], w["claim"], assignment][w["status"]] += 1
            self.assertEqual(len(seen), n * 3)
            for counts in assignments.values():
                self.assertEqual(sorted(counts.values()), [2, 2, 2])

    def test_each_required_passage_changes_the_answer(self):
        for split, count in (("dev", 48), ("test", 72)):
            axes = [triples(split, kind) for kind in ("assignment", "threshold", "reading")]
            distinct = set()
            for case in zip(*axes, strict=True):
                anchors, varied, records = set(), set(), set()
                for group in case:
                    self.assertEqual(Counter(w["status"] for w in group),
                                     Counter(supported=1, contradicted=1, untraced=1))
                    passages = [w["prompt"].split(". ") for w in group]
                    changes = [i for i, col in enumerate(zip(*passages, strict=True), 1)
                               if len(set(col)) > 1]
                    self.assertEqual(len(changes), 1)
                    varied.update(changes)
                    for w in group:
                        key = w["claim"], w["prompt"]
                        records.add(key)
                        if w["status"] == "untraced":
                            anchors.add(key)
                        else:
                            self.assertIn(changes[0], w["sources"])
                self.assertEqual(len(anchors), 1)
                self.assertEqual(len(records), 7)
                self.assertEqual(len(varied), 3)
                self.assertEqual(len({len(text) for _, text in records}), 1)
                distinct.update(records)
            self.assertEqual(len(distinct), count * 7)

    def test_independent_reader_on_every_request(self):
        for split, n in (("dev", 48), ("test", 72)):
            report = evaluate(
                split, lambda p: oracle(p, "ABC"), reviewer=lambda p: oracle(p, "RSP")
            )
            totals = report["overall"]
            self.assertEqual(totals["strict_cases"], n)
            self.assertEqual(totals["exact_evidence"], 6 * n)
            self.assertEqual(totals["calls"], 14 * n)
            self.assertEqual(set(report["families"]), set(FAMILIES[split]))

    def test_overcitation_fails_even_with_correct_status(self):
        totals = evaluate(
            "test",
            lambda p: oracle(p, "ABC", True),
            reviewer=lambda p: oracle(p, "RSP", True),
        )["overall"]
        self.assertEqual(totals["status_correct"], 504)
        self.assertEqual(totals["exact_evidence"], 0)
        self.assertEqual(totals["strict_cases"], 0)

    def test_constant_and_disagreeing_reviews(self):
        report = control("test")
        self.assertEqual(report["overall"]["status_correct"], 72)
        self.assertEqual(report["overall"]["strict_cases"], 0)
        for status, row in report["confusion"].items():
            self.assertEqual(row["untraced"], 72 if status == "untraced" else 216)
        result = evaluate("dev", lambda _: "1 A 1", reviewer=lambda _: "1 S 1")
        counts = result["overall"]
        self.assertEqual(counts["unresolved"], 336)
        self.assertEqual(counts["strict_cases"], 0)
