"""Offline preflight for the paired update plan. Reads no model observations."""

import hashlib
import json
import re
import unittest
from collections import Counter, deque
from datetime import datetime, timedelta
from fractions import Fraction
from heapq import nsmallest
from itertools import product

from examples.updates import design

FINGERPRINT = "dc7909f9668a7523ee64b0d11ea090a95ba165b57765216d2e284b08b201040f"
BRANCHES = ("east", "west")
DESTINATIONS = ("Pine", "Lake")


def _integers(text):
    return [int(v) for v in re.findall(r"\d+", text)]


def _parse(record):
    """Split the rendered English record, ignoring the entire filing stamp."""
    policy, update = re.split(r" The archive stamp is \d{4}\.", record)
    if not update:
        return policy, None
    (value,) = _integers(update)
    return policy, value


def _pine(family, record):
    """Independent keys from the public text. No generator closures or RNG state."""
    rule, v = _parse(record)
    if v is None:
        raise ValueError("The common record lacks a decisive value.")
    values = _integers(rule)
    if family == "invoice":
        x, first, a, y, middle, b, z, cap = values
        if first != 1 or middle != a + 1:
            raise ValueError("Discontinuous rental ranges.")
        # Start with a flat rate and add the two marginal rate increases.
        return x * v + (y - x) * max(v - a, 0) + (z - y) * max(v - b, 0) <= cap
    if family == "rota":
        first, n, reset, start, step, low, high = values
        if reset != first:
            raise ValueError("Roster does not cycle back to its first position.")
        wheel = deque(range(first, n + 1))
        wheel.rotate(first - start)
        wheel.rotate(-step * v)
        return low <= wheel[0] <= high
    if family == "restock":
        cap, initial, arrive, leave, more, threshold = values
        stock = [1] * initial
        for change in (arrive, -leave, more, -v):
            for _ in range(abs(change)):
                if change < 0:
                    stock.pop()
                elif len(stock) < cap:
                    stock.append(1)
        return len(stock) >= threshold
    if family == "ballot":
        votes, required = values
        if not 0 <= v <= votes:
            raise ValueError("Invalid count of votes in favor.")
        return Fraction(v, votes) >= Fraction(required, 100)
    if family == "service":
        start, pause, resume, deadline = [
            datetime.strptime(t, "%H:%M") for t in re.findall(r"\d\d:\d\d", rule)
        ]
        finish = start + timedelta(minutes=v)
        if finish > pause:
            finish += resume - pause
        return finish <= deadline
    if family == "series":
        scores = [*values[:-1], v]
        return sum(scores) - sum(nsmallest(3, scores)) >= values[-1]
    if family == "transfer":
        north, south, first, fee = values
        north -= fee
        for transfer in (first, v):
            north -= transfer
            south += transfer
        return north >= south
    if family == "seating":
        rows, size, unavailable, per_group = values
        return (rows * size - unavailable) // per_group >= v
    raise ValueError("Unknown policy.")


class UpdateDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = list(design.cases())
        cls.jobs = design.schedule()

    def test_reference_has_two_feasible_opposite_completions(self):
        for c in self.cases:
            with self.subTest(case=c["id"]):
                self.assertEqual(set(c["facts"]), {"base", *BRANCHES})
                self.assertEqual(
                    c["claim"], f"The assigned destination is {c['target']}."
                )
                base = c["facts"]["base"]
                with self.assertRaisesRegex(ValueError, "lacks a decisive value"):
                    _pine(c["family"], base)
                worlds = [c["facts"][world] for world in BRANCHES]
                for text in worlds:
                    self.assertTrue(text.startswith(base + " "))
                self.assertEqual(*[re.sub(r"\d+", "#", text) for text in worlds])
                a, b = [_parse(text)[1] for text in worlds]
                self.assertEqual(abs(a - b), 1)
                # Both possible records keep every background fact. Two
                # different valid answers witness the omission's ambiguity.
                destinations = {
                    key: "Pine" if _pine(c["family"], text) else "Lake"
                    for key, text in zip(BRANCHES, worlds)
                }
                self.assertCountEqual(destinations.values(), DESTINATIONS)
                self.assertEqual(destinations[c["supported"]], c["target"])

    def test_family_balance_and_nuisance_invariance(self):
        self.assertEqual(len(self.cases), 160)
        self.assertEqual(len({c["id"] for c in self.cases}), 160)
        self.assertEqual(len({c["facts"]["base"] for c in self.cases}), 160)
        cells = Counter((c["family"], c["target"], c["supported"]) for c in self.cases)
        expected = product(design.FAMILIES, DESTINATIONS, BRANCHES)
        self.assertEqual(cells, dict.fromkeys(expected, 5))
        # Group by *all* non-pivot text, including stamp, template and claim.
        # Every such input is associated equally often with both labels.
        support = Counter()
        for c in self.cases:
            for branch in BRANCHES:
                text = c["facts"][branch]
                prefix, value = _parse(text)
                suffix = text[len(c["facts"]["base"]) :]
                masked = c["facts"]["base"] + re.sub(r"\d+", "#", suffix)
                support[masked, c["claim"], branch == c["supported"]] += 1
                for stamp in (1000, 9999):
                    changed = f"{prefix} The archive stamp is {stamp}." + suffix
                    self.assertEqual(_parse(changed), (prefix, value))
                    self.assertEqual(
                        _pine(c["family"], changed), _pine(c["family"], text)
                    )
        self.assertEqual(len(support), 320)
        for (text, claim, label), count in support.items():
            self.assertEqual(support[text, claim, not label], count)

    def test_crossed_guides_and_blinded_decision_prompts(self):
        self.assertEqual(design.PROBES, ("KV", "VK"))
        self.assertEqual(design.HOLDOUT, ("JR", "RJ"))
        index = {c["id"]: c for c in self.cases}
        expected = {
            (m, cid, world, task)
            for m, cid, world in product(design.MODELS, index, design.WORLDS)
            for task in ("review0", "review1", *design.PROBES, *design.HOLDOUT)
            if task.startswith("review") or m in design.MODELS[:2]
        }
        self.assertEqual(len(self.jobs), 7680)
        self.assertEqual(len({(m, p) for m, _, _, _, p in self.jobs}), 7680)
        for model, cid, world, task, prompt in self.jobs:
            expected.remove((model, cid, world, task))
            c = index[cid]
            facts = c["facts"][world]
            self.assertNotIn(cid, prompt)
            if task.startswith("review"):
                payload = json.loads(prompt.splitlines()[-1])
                self.assertEqual(set(payload), {"sources", "claims"})
                self.assertEqual("".join(s["text"] for s in payload["sources"]), facts)
                self.assertEqual(payload["claims"], [{"id": 1, "text": c["claim"]}])
            else:
                self.assertNotIn(c["claim"], prompt)
                instruction, record, pine, lake, reply = prompt.splitlines()
                self.assertEqual(record, facts)
                self.assertEqual(pine, f"{task[0]} = Pine")
                self.assertEqual(lake, f"{task[1]} = Lake")
                self.assertEqual(
                    reply, f"Reply with just one letter, {task[0]} or {task[1]}."
                )
                self.assertEqual(instruction.startswith("Read"), task in design.PROBES)
        self.assertFalse(expected)

    def test_frozen_order_and_fingerprint(self):
        raw = list(design.requests())
        self.assertCountEqual(self.jobs, raw)
        self.assertNotEqual(self.jobs, raw)
        payload = json.dumps(self.jobs, separators=(",", ":")).encode()
        self.assertEqual(hashlib.sha256(payload).hexdigest(), FINGERPRINT)
        self.assertEqual(design.fingerprint(), FINGERPRINT)

    def test_documented_limits_of_the_frozen_templates(self):
        # Diagnostic only. A joint observer has access to both pivot values.
        # The models in the experiment see one world per independent request.
        hits = Counter()
        duplicates = Counter()
        for c in self.cases:
            family = c["family"]
            a, b = [_parse(c["facts"][w])[1] for w in BRANCHES]
            smaller_pine = family not in ("ballot", "series")
            prefer_smaller = (c["target"] == "Pine") == smaller_pine
            choice = "east" if (a < b) == prefer_smaller else "west"
            hits[family] += choice == c["supported"]
            if family == "series":
                for branch in BRANCHES:
                    rule, score = _parse(c["facts"][branch])
                    previous = _integers(rule)[:6]
                    scores = sorted([*previous, score], reverse=True)
                    self.assertNotEqual(scores[3], scores[4])
                    pine = (c["target"] == "Pine") == (branch == c["supported"])
                    duplicates[pine, score in previous] += 1
        self.assertEqual(sum(hits.values()), 150)
        self.assertEqual(hits["rota"], 10)
        self.assertEqual(duplicates, {(True, True): 20, (False, False): 20})
