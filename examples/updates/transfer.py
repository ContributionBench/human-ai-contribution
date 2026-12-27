"""Fresh policy templates to test a fixed decision forecast on new records."""

from random import Random

from contributionbench.ideas import plan_ideas

from .design import HOLDOUT, MODELS, PROBES, decision

FAMILIES = ("permit", "handoff", "priority", "packing", "rebate", "attendance")
SEED = 90417
N = 12


def _record(f, rng):
    """Return background and two possible completions in Pine, Lake order."""
    a, b, c, d = rng.sample(
        ["amber", "jade", "ivory", "indigo", "silver", "bronze", "red", "blue"], 4
    )
    if f == "permit":
        return (
            f"A {a} pass normally sends the visitor to Pine, and a {b} pass to Lake. During maintenance both passes work in reverse. A {c} pass always leads to Pine. Maintenance is in progress.",
            f"The visitor carries a {b} pass.",
            f"The visitor carries a {a} pass.",
        )
    if f == "handoff":
        return (
            f"Four workers, named {a.title()}, {b.title()}, {c.title()} and {d.title()}, each hold one card. {a.title()} holds the Pine card and {b.title()} the Lake card. First {c.title()} exchanges cards with {b.title()}. Then {a.title()} exchanges with {d.title()}. Use the location on the selected worker's final card.",
            f"Select {d.title()}.",
            f"Select {c.title()}.",
        )
    if f == "priority":
        return (
            f"A request goes to Lake by default. An urgent tag sends it to Pine. A {b} stamp cancels urgency. A {c} stamp only cancels urgency on unsigned requests. This request is signed and marked urgent.",
            f"Its only stamp is {c}.",
            f"Its only stamp is {b}.",
        )
    x, y, z = rng.randint(3, 9), rng.randint(11, 19), rng.randint(4, 13)
    if f == "packing":
        cap = x * y
        return (
            f"Each crate holds {x} units. Reserve {z} complete crates for a different batch. There are {y + z} crates in total. A load fits at Pine if the remaining crates suffice. An overflow sends the entire load to Lake.",
            f"The load has {cap} units.",
            f"The load has {cap + 1} units.",
        )
    if f == "rebate":
        total = x * y + z
        return (
            f"An order ships to Pine if it costs at least {total} credits after discounts, or to Lake otherwise. The order includes {x + 1} items at {y} credits each, with a {z} credit shipping fee included in the test. Discounts apply to the order total.",
            f"The discount is {y} credits.",
            f"The discount is {y + 1} credits.",
        )
    if f == "attendance":
        k = rng.randint(6, 20)
        return (
            f"A meeting starts with {x} members. Then {y} arrive and {z} leave. Another group joins at the end. At least {x + y - z + k} present at the end means Pine. Otherwise the record goes to Lake.",
            f"The final group has {k} members.",
            f"The final group has {k - 1} members.",
        )
    raise ValueError("Unknown family.")


def cases():
    for family in FAMILIES:
        rng = Random(f"{SEED} orders {family}")
        orders = [(a, b) for a in (0, 1) for b in (0, 1)] * (N // 4)
        rng.shuffle(orders)
        for i, (target, first) in enumerate(orders):
            cid = f"{family}-{i + 1:02}"
            base, pine, lake = _record(family, Random(f"{SEED} record {cid}"))
            base += f" File reference {Random(f'{SEED} ref {cid}').randrange(100000, 1000000)}."
            dest = ("Pine", "Lake")[target]
            yield {
                "family": family,
                "id": cid,
                "target": dest,
                "claim": f"The assigned destination is {dest}.",
                "facts": {
                    "base": base,
                    "east": base + " " + (pine, lake)[first],
                    "west": base + " " + (lake, pine)[first],
                },
                "supported": "east" if first == target else "west",
            }


def schedule():
    jobs = []
    for c in cases():
        for world, facts in c["facts"].items():
            for i, guide in enumerate(plan_ideas(facts, [c["claim"]])):
                jobs.append((MODELS[2 + i], c["id"], world, f"review{i}", guide))
            for m in MODELS[:2]:
                for k in (*PROBES, *HOLDOUT):
                    jobs.append((m, c["id"], world, k, decision(facts, k)))
    Random(SEED).shuffle(jobs)
    return jobs
