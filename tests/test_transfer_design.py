"""Offline transfer preflight. Derive answers solely from the rendered records."""

import hashlib
import json
import re
import unittest
from collections import Counter, defaultdict
from itertools import product

from examples.updates import transfer

FINGERPRINT = "eca78f6c80f2972c3727e326a9bdcdc1a0544d89d44f16404ce544489ffbcffc"
BRANCHES = ("east", "west")
DESTINATIONS = ("Pine", "Lake")


def _split(text):
    policy, ref, update = re.fullmatch(
        r"(.+) File reference ([1-9]\d{5})\.(?: (.+))?", text
    ).groups()
    return policy, ref, update


def _numbers(text):
    return [int(n) for n in re.findall(r"\d+", text)]


def _route(family, text):
    """Solve the given branch without case metadata, paired inputs or RNG."""
    policy, _, update = _split(text)
    if not update:
        raise ValueError("The input needed to determine the destination is missing.")
    if family == "permit":
        first, normal, second, other = re.search(
            r"A (\w+) pass normally sends the visitor to (\w+), and a (\w+) pass to (\w+)",
            policy,
        ).groups()
        routes = {first: normal, second: other}
        if "Maintenance is in progress." in policy:
            routes[first], routes[second] = routes[second], routes[first]
        permanent, destination = re.search(
            r"A (\w+) pass always leads to (\w+)", policy
        ).groups()
        routes[permanent] = destination
        return routes[re.fullmatch(r"The visitor carries a (\w+) pass\.", update)[1]]
    if family == "handoff":
        people = re.search(r"named (\w+), (\w+), (\w+) and (\w+),", policy).groups()
        cards = dict.fromkeys(people)
        holder, first, partner, second = re.search(
            r"(\w+) holds the (\w+) card and (\w+) the (\w+) card", policy
        ).groups()
        cards[holder], cards[partner] = first, second
        for a, b in re.findall(r"(\w+) exchanges(?: cards)? with (\w+)", policy):
            cards[a], cards[b] = cards[b], cards[a]
        # Read the final selection as identifying a worker in this record.
        return cards[re.fullmatch(r"Select (\w+)\.", update)[1]]
    if family == "priority":
        default = re.search(r"goes to (\w+) by default", policy)[1]
        urgent = re.search(r"urgent tag sends it to (\w+)", policy)[1]
        always = re.search(r"A (\w+) stamp cancels urgency", policy)[1]
        conditional = re.search(r"A (\w+) stamp only cancels urgency", policy)[1]
        stamp = re.fullmatch(r"Its only stamp is (\w+)\.", update)[1]
        signed = "request is signed" in policy
        cancel = stamp == always or (stamp == conditional and not signed)
        return urgent if "marked urgent" in policy and not cancel else default
    (amount,) = _numbers(update)
    if family == "packing":
        limit, reserved, total = _numbers(policy)
        required, partial = divmod(amount, limit)
        return "Pine" if required + bool(partial) + reserved <= total else "Lake"
    if family == "rebate":
        threshold, count, price, shipping = _numbers(policy)
        charges = [price] * count + [shipping, -amount]
        return "Pine" if sum(charges) >= threshold else "Lake"
    if family == "attendance":
        initial, arrivals, departures, threshold = _numbers(policy)
        attendees = [1] * initial
        attendees.extend([1] * arrivals)
        for _ in range(departures):
            attendees.pop()
        attendees.extend([1] * amount)
        return "Pine" if len(attendees) >= threshold else "Lake"
    raise ValueError("Unexpected family.")


def _shortcut(family, text):
    """Hindsight stress check on a single complete world, without its file ID."""
    rule, _, update = _split(text)
    if family == "permit":
        return update.split()[-2] == re.findall(r"(\w+) pass ", rule)[1]
    if family == "handoff":
        return update.split()[1][:-1] == rule.split(", each")[0].split()[-1]
    if family == "priority":
        return update.split()[-1][:-1] == re.findall(r"(\w+) stamp ", rule)[1]
    (amount,) = _numbers(update)
    if family == "packing":
        return amount % _numbers(rule)[0] == 0
    if family == "rebate":
        return amount == int(re.search(r"at (\d+) credits each", rule)[1])
    if family == "attendance":
        return sum(_numbers(rule + update)) % 2 == 0
    raise ValueError("Unexpected family.")


class TransferDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = list(transfer.cases())
        cls.schedule = transfer.schedule()

    def test_rendered_answers_and_reference_ambiguity(self):
        for c in self.cases:
            with self.subTest(case=c["id"]):
                family = c["family"]
                self.assertEqual(
                    c["claim"], f"The assigned destination is {c['target']}."
                )
                base = c["facts"]["base"]
                with self.assertRaisesRegex(ValueError, "missing"):
                    _route(family, base)
                answers = {}
                for branch in BRANCHES:
                    text = c["facts"][branch]
                    self.assertTrue(text.startswith(base + " "))
                    answers[branch] = _route(family, text)
                    changed = re.sub(
                        r"File reference \d+", "File reference 999999", text
                    )
                    self.assertEqual(_route(family, changed), answers[branch])
                # Opposite feasible completions witness the ambiguity of the base.
                self.assertCountEqual(answers.values(), DESTINATIONS)
                self.assertEqual(answers[c["supported"]], c["target"])

    def test_balance_and_repeated_backgrounds(self):
        self.assertEqual(len(self.cases), 72)
        self.assertEqual(len({c["id"] for c in self.cases}), 72)
        self.assertEqual(len({_split(c["facts"]["base"])[1] for c in self.cases}), 72)
        cells = Counter((c["family"], c["target"], c["supported"]) for c in self.cases)
        keys = product(transfer.FAMILIES, DESTINATIONS, BRANCHES)
        self.assertEqual(cells, dict.fromkeys(keys, 3))
        groups = defaultdict(list)
        for case in self.cases:
            rules, _, _ = _split(case["facts"]["base"])
            updates = tuple(sorted(_split(case["facts"][b])[2] for b in BRANCHES))
            groups[rules, updates].append(case["id"])
        self.assertEqual(len(groups), 70)
        self.assertCountEqual(
            [ids for ids in groups.values() if len(ids) > 1],
            [["priority-01", "priority-12"], ["rebate-03", "rebate-05"]],
        )

    def test_frozen_blinded_requests_and_crossed_labels(self):
        payload = json.dumps(self.schedule, separators=(",", ":")).encode()
        self.assertEqual(hashlib.sha256(payload).hexdigest(), FINGERPRINT)
        self.assertEqual(len(self.schedule), 2160)
        self.assertEqual(len({(m, p) for m, _, _, _, p in self.schedule}), 2160)
        index = {c["id"]: c for c in self.cases}
        codes = ("KV", "VK", "JR", "RJ")
        expected = {
            (cid, w, m, task)
            for cid, w in product(index, ("base", *BRANCHES))
            for m, task in [
                (transfer.MODELS[2], "review0"),
                (transfer.MODELS[3], "review1"),
                *product(transfer.MODELS[:2], codes),
            ]
        }
        for model, cid, world, task, prompt in self.schedule:
            expected.remove((cid, world, model, task))
            c = index[cid]
            facts = c["facts"][world]
            self.assertNotIn(cid, prompt)
            if task in codes:
                lead, record, pine, lake, reply = prompt.splitlines()
                self.assertEqual(record, facts)
                self.assertNotIn(c["claim"], prompt)
                self.assertEqual(
                    (pine, lake), (f"{task[0]} = Pine", f"{task[1]} = Lake")
                )
                self.assertEqual(lead.startswith("Read"), task in ("KV", "VK"))
                self.assertTrue(reply.endswith(f"{task[0]} or {task[1]}."))
            else:
                body = json.loads(prompt.splitlines()[-1])
                self.assertEqual(set(body), {"sources", "claims"})
                self.assertEqual("".join(s["text"] for s in body["sources"]), facts)
                self.assertEqual(body["claims"], [{"id": 1, "text": c["claim"]}])
        self.assertFalse(expected)

    def test_single_record_shortcuts_on_frozen_examples(self):
        # These shortcuts characterize the templates. No inference about
        # whether a particular model actually used a shortcut follows.
        totals = Counter()
        for c in self.cases:
            for branch in BRANCHES:
                f, text = c["family"], c["facts"][branch]
                totals[f] += _shortcut(f, text) == (_route(f, text) == "Pine")
        self.assertEqual(totals, dict.fromkeys(transfer.FAMILIES, 24))

    def test_shortcuts_do_not_solve_the_general_rules(self):
        for c in self.cases:
            f, base = c["family"], c["facts"]["base"]
            policy = _split(base)[0]
            if f == "permit":
                other = re.search(r"A (\w+) pass always leads", policy)[1]
                update = f"The visitor carries a {other} pass."
            elif f == "handoff":
                base = re.sub(
                    r"First (\w+) exchanges cards with (\w+)\. Then (\w+) exchanges with (\w+)\.",
                    r"First \1 exchanges cards with \3. Then \2 exchanges with \4.",
                    base,
                )
                update = _split(c["facts"]["east"])[2]
            elif f == "priority":
                base = base.replace("marked urgent", "marked nonurgent")
                stamp = re.search(r"A (\w+) stamp only cancels", policy)[1]
                update = f"Its only stamp is {stamp}."
            elif f == "packing":
                size, reserved, total = _numbers(policy)
                update = f"The load has {size * (total - reserved + 1)} units."
            elif f == "rebate":
                update = f"The discount is {_numbers(policy)[2] - 1} credits."
            else:
                amount = max(_numbers(_split(c["facts"][b])[2])[0] for b in BRANCHES)
                update = f"The final group has {amount - 2} members."
            text = base + " " + update
            self.assertNotEqual(_shortcut(f, text), _route(f, text) == "Pine", c["id"])
