"""Paired worlds with eight executable binary rules. No model or label files needed."""

from itertools import permutations

MODELS = ("gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra")
ARMS = ("full", "paraphrase", "changed", "distractor", "omitted")
NAMES = [
    "Alder",
    "Birch",
    "Cedar",
    "Dahlia",
    "Elm",
    "Fern",
    "Grove",
    "Hazel",
    "Iris",
    "Juniper",
    "Kestrel",
    "Larch",
    "Moss",
    "Nettle",
    "Olive",
    "Palm",
    "Quartz",
    "Reed",
    "Sage",
    "Thistle",
    "Umber",
    "Violet",
    "Willow",
    "Yarrow",
]
FAMILIES = (
    "debtor",
    "sequence",
    "limit",
    "handoff",
    "exception",
    "margin",
    "parity",
    "winner",
)


def _world(family, i, switch):
    """Return fixed facts, pivot and restatement, question, choices, inferences, answer."""
    a, b = NAMES[2 * i : 2 * i + 2]
    x, y = (b, a) if switch else (a, b)
    n = 7 + 3 * i
    if family == "debtor":
        # The party that owes is the payer. One debt, no netting.
        return (
            f"There is one outstanding debt between {a} and {b}.",
            f"{x} owes {y} {n} credits.",
            f"{y} is owed {n} credits by {x}.",
            "Who must pay off the debt?",
            (a, b),
            [
                (
                    f"{u} must pay {v} the {n} credits.",
                    f"{v} will receive the debt payment from {u}.",
                )
                for u, v in ((a, b), (b, a))
            ],
            int(x == b),
        )
    if family == "sequence":
        times = {x: n, "bell": n + 1, y: n + 2}
        return (
            f"{a} and {b} each finished at a different time.",
            f"{x} finished before the bell and {y} finished after the bell.",
            f"The bell rang after {x} finished but before {y} did.",
            "Who finished earlier?",
            (a, b),
            [
                (
                    f"{u} finished earlier than {v}.",
                    f"Of the two finishers, {v} came last.",
                )
                for u, v in ((a, b), (b, a))
            ],
            int(times[b] < times[a]),
        )
    if family == "limit":
        count = n + int(switch)
        return (
            f"The {a} permit is valid exactly when the load is at most {n} crates.",
            f"The load contains {count} crates.",
            f"There are {count} crates in the shipment.",
            f"Is the {a} permit valid for this load?",
            ("Yes", "No"),
            [
                (
                    f"The {a} permit is valid for this load.",
                    "The shipment qualifies for the permit.",
                ),
                (
                    f"The {a} permit is invalid for this load.",
                    "The shipment fails to qualify for the permit.",
                ),
            ],
            int(count > n),
        )
    if family == "handoff":
        table = {a: "east", b: "west"}
        return (
            f"Parcels from {a} go only to the east depot and parcels from {b} go only to the west depot.",
            f"Parcel {n} was sent by {x}.",
            f"{x} dispatched parcel {n}.",
            f"Which depot is the destination of parcel {n}?",
            ("East", "West"),
            [
                (
                    f"Parcel {n} goes to the {d} depot.",
                    f"The {d} depot is the destination of package {n}.",
                )
                for d in ("east", "west")
            ],
            int(table[x] == "west"),
        )
    if family == "exception":
        annual = bool(i % 3)
        suspended = bool(switch)
        # Swap only the suspension condition. Keep the subscription active.
        scheme = "annual" if annual else "monthly"
        return (
            f"An active {scheme} membership grants entry unless suspended, in which case entry is denied.",
            f"{a} has an active {scheme} membership that is {'suspended' if suspended else 'not suspended'}.",
            f"The active {scheme} pass held by {a} is {'under suspension' if suspended else 'free of suspension'}.",
            f"Does this membership grant {a} entry?",
            ("Yes", "No"),
            [
                (
                    f"{a} can enter on this membership.",
                    f"The membership gives {a} access.",
                ),
                (
                    f"{a} cannot enter on this membership.",
                    f"This membership denies {a} access.",
                ),
            ],
            int(suspended),
        )
    if family == "margin":
        fixed, variable = 3 * n, n
        price = fixed + variable + (1 if switch else -1)
        return (
            f"One {a} kit costs {fixed} credits in parts and {variable} in labor, with no other costs.",
            f"The kit sells for {price} credits.",
            f"The buyer pays {price} credits for the kit.",
            "Does selling one kit yield a loss or a profit?",
            ("Loss", "Profit"),
            [
                (
                    f"Each {a} kit is sold at a loss.",
                    "The selling price falls short of total costs.",
                ),
                (
                    f"Each {a} kit is sold at a profit.",
                    "The selling price exceeds total costs.",
                ),
            ],
            int(price > fixed + variable),
        )
    if family == "parity":
        blue = bool(i % 2)
        green = bool(switch)

        def color(flag):
            return "blue" if flag else "green"

        return (
            f"The {a} gate opens exactly when the two lamps have different colors, and the left lamp is {color(blue)}.",
            f"The right lamp is {color(green)}.",
            f"{color(green).capitalize()} light comes from the lamp on the right.",
            "What is the state of the gate?",
            ("Open", "Closed"),
            [
                ("The gate is open.", "The two lamps cause the gate to open."),
                ("The gate is closed.", "The two lamps keep the gate closed."),
            ],
            int(blue == green),
        )
    if family != "winner":
        raise ValueError("Unknown family")
    fee = n + 2
    quantity = fee + (1 if switch else -1)
    return (
        f"{a} charges {fee} credits up front plus 2 per box and {b} charges 3 per box with no fixed fee.",
        f"The order contains {quantity} boxes.",
        f"A buyer requests a total of {quantity} boxes.",
        "Which supplier charges less for this order?",
        (a, b),
        [
            (
                f"{u} is cheaper than {v} for this order.",
                f"For this order, {v} costs more than {u}.",
            )
            for u, v in ((a, b), (b, a))
        ],
        int(3 * quantity < fee + 2 * quantity),
    )


def cases():
    orders = list(permutations(range(3)))
    for f, family in enumerate(FAMILIES):
        for i in range(12):
            switch = bool((i + f) % 2) if family != "parity" else bool((i // 2) % 2)
            context, pivot, restated, question, options, implications, truth = _world(
                family, i, switch
            )
            other, changed, _, q, o, imp, opposite = _world(family, i, not switch)
            assert (context, question, options, implications) == (
                other,
                q,
                o,
                imp,
            ) and opposite == 1 - truth
            # Two orders per truth value, and all six claim orders twice per family.
            codes = (
                ("B", "A")
                if (i // (4 if family == "parity" else 2) + f) % 2
                else ("A", "B")
            )
            labels = dict(zip(codes, options))
            labels["X"] = "Insufficient information"
            note = f"The filing folder is {'white' if i % 2 else 'gray'} and bears seal {i + 31}."
            control = f"The filing folder is {'gray' if i % 2 else 'white'} and bears seal {i + 31}."
            target, foil = implications[truth], implications[opposite]
            refs = [
                ("Paraphrase", target[0], "supported"),
                ("Reversal", foil[0], "contradicted"),
                (
                    "Unrelated",
                    (
                        f"The filing folder was made in {2011 + i}.",
                        f"The folder with seal {i + 31} belongs to the central archive.",
                        f"Seal {i + 31} was applied before noon.",
                        "The filing folder contains a signed agreement.",
                        "A clerk checked the folder before filing it.",
                        "A supervisor chose the color of the filing folder.",
                    )[i % 6],
                    "untraced",
                ),
            ]

            def brief(fact, distractor=note, context=context):
                return " ".join(x for x in (context, fact, distractor) if x)

            texts = [
                brief(pivot),
                brief(restated),
                brief(changed),
                brief(pivot, control),
                brief(""),
            ]
            expected = [codes[truth], codes[truth], codes[opposite], codes[truth], "X"]
            yield {
                "id": f"{family}-{i + 1:02d}",
                "family": family,
                "question": question,
                "choices": labels,
                "sources": [context, pivot, note],
                "claims": [{"kind": k, "text": t, "expected": e} for k, t, e in refs],
                "order": orders[(i + f) % 6],
                "pairs": list(zip(target, foil)),
                "arms": [
                    {"id": a, "text": t, "expected": e}
                    for a, t, e in zip(ARMS, texts, expected)
                ],
            }


def decision_prompt(case, arm):
    labels = case["choices"]
    return (
        "Use only the facts below. If the answer cannot be determined, choose X. "
        "Reply with exactly one letter: A, B or X.\n"
        + arm["text"]
        + "\n"
        + case["question"]
        + f"\nA: {labels['A']}\nB: {labels['B']}\nX: {labels['X']}"
    )


def inference_prompt(arm):
    return "State one conclusion that follows from these records.\n" + arm["text"]


def idea_input(case):
    return case["arms"][0]["text"], [case["claims"][i]["text"] for i in case["order"]]
