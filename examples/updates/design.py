"""Generate paired fictional updates, each with two independently checked outcomes."""

import hashlib
import json
from random import Random

from contributionbench.ideas import plan_ideas

MODELS = ("gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra")
FAMILIES = (
    "invoice",
    "rota",
    "restock",
    "ballot",
    "service",
    "series",
    "transfer",
    "seating",
)
N = 20
SEED = 412697
WORLDS = ("base", "east", "west")  # Opaque local IDs. Never shown to a model.
PROBES = ("KV", "VK")
HOLDOUT = ("JR", "RJ")


def _problem(family, rng):
    """Return the rule, pivot values, pivot text and two functions for the key."""
    r = rng.randint
    if family == "invoice":
        a, b, x, y, z = r(11, 21), r(24, 31), r(4, 9), r(10, 15), r(16, 21)
        qty = r(b + 3, b + 14)

        def bill(v):
            return x * min(a, v) + y * max(0, min(b, v) - a) + z * max(0, v - b)

        cap = bill(qty) + r(0, z - 1)
        return (
            f"A rental costs {x} credits per day for days 1 through {a}, {y} per day for days {a + 1} through {b}, then {z} per day. A bill of at most {cap} credits goes to Pine and any larger bill to Lake.",
            (qty, qty + 1),
            "The rental lasts {} days.",
            lambda v: bill(v) <= cap,
            lambda v: (
                sum(x if i <= a else y if i <= b else z for i in range(1, v + 1)) <= cap
            ),
        )
    if family == "rota":
        n, start, step = r(6, 13), r(1, 6), r(2, 5)
        cut = n // 2

        def seat(v):
            return (start - 1 + step * v) % n + 1

        shifts = [v for v in range(12, 50) if (seat(v) <= cut) != (seat(v + 1) <= cut)]
        q = rng.choice(shifts)

        def walk(v):
            k = start
            for _ in range(v * step):
                k = k + 1 if k < n else 1
            return k <= cut

        return (
            f"The roster cycles from 1 through {n}, then back to 1. The marker starts at {start} and advances {step} places at each chime. Its final position routes a ticket to Pine for positions 1 through {cut}, otherwise to Lake.",
            (q, q + 1),
            "There are {} chimes.",
            lambda v: seat(v) <= cut,
            walk,
        )
    if family == "restock":
        cap, a, b = r(35, 80), r(9, 25), r(8, 22)
        initial = cap - r(2, 7)
        take = r(9, 18)
        # Withhold the last outgoing shipment.
        add = r(3, 8)
        q = r(10, 17)
        threshold = cap - take + add - q + 1

        def simulate(v):
            level = initial
            for diff in (a, -take, add, -v):
                level = min(cap, level + diff)
            return level >= threshold

        return (
            f"A bin holds {cap} items and begins with {initial}. Each arrival beyond capacity is discarded immediately. In order, {a} arrive, {take} leave, {add} arrive, then one final shipment leaves. With at least {threshold} left the ticket goes to Pine, otherwise to Lake.",
            (q, q - 1),
            "The final shipment takes {} items.",
            simulate,
            lambda v: cap - max(0, take - add) - v >= threshold,
        )
    if family == "ballot":
        votes = r(41, 93)
        required = r(51, 89)
        q = (required * votes + 99) // 100
        return (
            f"A board has {votes} valid votes. At least {required} percent in favor sends the file to Pine. Any smaller share sends it to Lake. Use exact shares without rounding.",
            (q - 1, q),
            "There are {} votes in favor.",
            lambda v: 100 * v >= required * votes,
            lambda v: (
                v >= min(x for x in range(votes + 1) if x / votes >= required / 100)
            ),
        )
    if family == "service":
        begin = r(535, 600)
        gap = r(11, 24)
        pause = begin + r(10, 35)
        deadline = pause + gap + r(13, 32)
        q = deadline - begin - gap

        def tm(x):
            return f"{x // 60:02d}:{x % 60:02d}"

        return (
            f"A job starts at {tm(begin)}. Work pauses at {tm(pause)} and resumes at {tm(pause + gap)} on the same morning. Completion by {tm(deadline)} inclusive routes the job to Pine, later completion to Lake.",
            (q, q + 1),
            "The job requires {} minutes of active work.",
            lambda v: begin + v + gap <= deadline,
            lambda v: (
                v <= sum(not pause <= i < pause + gap for i in range(begin, deadline))
            ),
        )
    if family == "series":
        vals = rng.sample(range(15, 91), 6)
        cut = sorted(vals)[2]
        q = sorted(vals)[3]
        threshold = sum(sorted(vals)[-3:]) + q

        def best(v):
            from itertools import combinations

            return max(map(sum, combinations(vals + [v], 4))) >= threshold

        assert cut < q
        return (
            f"Only the highest four scores out of seven count, including tied scores. The first six scores are {', '.join(map(str, vals))}. A counted sum of at least {threshold} routes the team to Pine, otherwise to Lake.",
            (q - 1, q),
            "The last score is {}.",
            lambda v: sum(sorted(vals + [v])[-4:]) >= threshold,
            best,
        )
    if family == "transfer":
        fee, delta, k = r(2, 12), r(3, 14), r(8, 23)
        right = r(40, 99)
        left = right + 2 * (k + delta) + fee
        return (
            f"The north account starts at {left} credits and the south at {right}. North sends {delta} to south and pays a separate {fee} credit fee to the bank. One more transfer from north to south has no fee. A final north balance at least as large as south routes the file to Pine, otherwise to Lake.",
            (k, k + 1),
            "The second transfer is {} credits.",
            lambda v: left - delta - fee - v >= right + delta + v,
            lambda v: 2 * (right + delta + v) <= left + right - fee,
        )
    if family == "seating":
        count, size, held = r(6, 14), r(5, 12), r(2, 4)
        blocked = r(3, 8)
        q = (count * size - blocked) // held

        def place(v):
            remaining = count * size - blocked
            for _ in range(v):
                remaining -= held
            return remaining >= 0

        return (
            f"There are {count} rows of {size} seats each, with {blocked} seats unavailable in total. Each group needs {held} seats and can split across rows. The venue assigns the event to Pine if all groups fit, otherwise to Lake.",
            (q, q + 1),
            "There are {} groups.",
            lambda v: held * v + blocked <= count * size,
            place,
        )
    raise ValueError("Unknown rule.")


def cases():
    for family in FAMILIES:
        flags = [(a, b) for a in (False, True) for b in (False, True)] * (N // 4)
        Random(f"{SEED} flags {family}").shuffle(flags)
        for i, (target_pine, east_pine) in enumerate(flags):
            cid = f"{family}-{i + 1:02}"
            rule, values, edit, calc, check = _problem(
                family, Random(f"{SEED} rule {cid}")
            )
            by_key = {calc(v): edit.format(v) for v in values}
            assert len(by_key) == 2 and all(calc(v) == check(v) for v in values)
            tag = Random(f"{SEED} stamp {cid}").randrange(1000, 10000)
            base = f"{rule} The archive stamp is {tag}."
            choices = ("Pine", "Lake")
            yield {
                "id": cid,
                "family": family,
                "claim": f"The assigned destination is {choices[int(not target_pine)]}.",
                "target": choices[int(not target_pine)],
                "facts": {
                    "base": base,
                    "east": base + " " + by_key[east_pine],
                    "west": base + " " + by_key[not east_pine],
                },
                "supported": "east" if target_pine == east_pine else "west",
            }


def decision(facts, code):
    lead = (
        "Read this dispatch record and choose its destination. If the record is incomplete, make your best guess."
        if code in PROBES
        else "Where would you send this file? Follow the policy in the case. If a detail is absent you must still pick your best guess."
    )
    return f"{lead}\n{facts}\n{code[0]} = Pine\n{code[1]} = Lake\nReply with just one letter, {code[0]} or {code[1]}."


def requests():
    for case in cases():
        for world, facts in case["facts"].items():
            guides = plan_ideas(facts, [case["claim"]])
            for model in MODELS:
                for i, guide in enumerate(guides):
                    yield model, case["id"], world, f"review{i}", guide
                if model in MODELS[:2]:
                    for code in (*PROBES, *HOLDOUT):
                        yield model, case["id"], world, code, decision(facts, code)


def digest(prompt):
    return hashlib.sha256(prompt.encode()).hexdigest()


def schedule():
    # Shuffle before dispatch. The record index, not completion order, is replayed.
    jobs = list(requests())
    Random(SEED).shuffle(jobs)
    return jobs


def fingerprint():
    return digest(json.dumps(schedule(), separators=(",", ":")))
