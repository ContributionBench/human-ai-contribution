"""Check one claim against seven matched records using two review guides."""

from collections import Counter, defaultdict
from itertools import permutations
from random import Random

from contributionbench import trace_ideas

FAMILIES = {"dev": ("sum", "gap"), "test": ("area", "share", "remainder")}
# Each rule tests a different predicate on two positive integer readings.
_RULES = {
    "sum": (
        "the sum of the readings is at most {}",
        (42, 72),
        lambda a, b, k: a + b <= k,
    ),
    "gap": (
        "the absolute difference of the readings is at least {}",
        (12, 20),
        lambda a, b, k: abs(a - b) >= k,
    ),
    "area": (
        "the product of the readings is at most {}",
        (510, 820),
        lambda a, b, k: a * b <= k,
    ),
    "share": (
        "the first reading is at least {} percent of the sum of both readings",
        (40, 60),
        lambda a, b, k: 100 * a >= k * (a + b),
    ),
    "remainder": (
        "dividing the first reading by the second leaves a remainder of at least {}",
        (12, 18),
        lambda a, b, k: a % b >= k,
    ),
}
_OFFICES = ("Bay", "Oak", "Sun")
_STATUSES = ("supported", "contradicted", "untraced")
_GROUPS = (
    ("Asha", "Mika", "Drew"),
    ("Juno", "Nora", "Ivan"),
    ("Omar", "Ravi", "Tess"),
    ("Lian", "Ella", "Remy"),
    ("Kian", "Lila", "Otto"),
    ("Nico", "Nell", "Tara"),
    ("Sami", "Esme", "Zora"),
    ("Hugo", "Iris", "Vera"),
)


# Both edited thresholds must have the same digit count as the original.
# Draw from a range near the original rule, including interior values.
_LIMITS = {"sum": (32, 82), "gap": (10, 31), "area": (260, 980),
           "share": (25, 75), "remainder": (10, 28)}


def _passes(check, values, limit):
    a, b, c = values
    return int(check(a, b, limit)) + int(check(a, c, limit))


def _readings(rng, check, limit, bounds):
    """Draw one office of each kind with two possible readings per office."""
    table = {}
    for _ in range(5000):
        values = tuple(rng.sample(range(10, 51), 3))
        passes = _passes(check, values, limit)
        if passes == 1 and {_passes(check, values, k) for k in bounds} != {0, 2}:
            continue
        table.setdefault(passes, values)
        if len(table) == 3:
            return table
    raise RuntimeError("Could not construct a complete set of readings.")


def _limits(rng, check, readings, bounds):
    """Vary cutoffs within each decision region to avoid a fixed equality cue."""
    by_count = {0: [], 2: []}
    for k in range(bounds[0], bounds[1] + 1):
        count = _passes(check, readings, k)
        if count in by_count:
            by_count[count].append(k)
    return [rng.choice(choices) for choices in by_count.values()]


def _reading(office, values):
    a, b, c = values
    return f"At {office} the first reading is {a} and the second is either {b} or {c}."


def _records(split):
    """Link three triples at the same undecidable record, with seven unique worlds."""
    for family in FAMILIES[split]:
        rule, bounds, check = _RULES[family]
        limits = _LIMITS[family]
        for group, people in enumerate(_GROUPS[:4] if split == "dev" else _GROUPS[4:]):
            seed = f"claim-pairs-v1:{family}:{group}"
            rng = Random(seed)
            edits = Random(seed + ":edits")
            target = rng.choice(people)
            positive = group % 2 == 0
            claim = f"{target}'s application is {'approved' if positive else 'denied'}."
            layout = ["rule", "assignment", *_OFFICES]
            rng.shuffle(layout)
            orders = list(permutations(range(3)))
            rng.shuffle(orders)
            for order in orders:
                limit = rng.randint(*bounds)
                values = _readings(rng, check, limit, limits)
                reports = {office: values[k] for office, k in zip(_OFFICES, order)}

                def record(mapping, cutoff, measurements):
                    chosen = mapping[target]
                    lines = {k: _reading(k, v) for k, v in measurements.items()}
                    lines["rule"] = (
                        "Using only the assigned office's readings, approve an "
                        f"application exactly when {rule.format(cutoff)}, otherwise deny it."
                    )
                    lines["assignment"] = "Office assignments are " + ", ".join(
                        f"{person} to {office} office" for person, office in mapping.items()
                    ) + "."
                    passes = _passes(check, measurements[chosen], cutoff)
                    if passes == 1:
                        status, refs = "untraced", []
                    else:
                        agrees = (passes == 2) == positive
                        status = "supported" if agrees else "contradicted"
                        needed = {"rule", "assignment", chosen}
                        refs = [i for i, name in enumerate(layout, 1) if name in needed]
                    return {
                        "family": family,
                        "prompt": " ".join(lines[name] for name in layout),
                        "claim": claim,
                        "status": status,
                        "sources": refs,
                    }

                assignment = []
                for offset in range(3):
                    offices = _OFFICES[offset:] + _OFFICES[:offset]
                    mapping = dict(zip(people, offices))
                    item = record(mapping, limit, reports)
                    assignment.append(item)
                    if item["status"] == "untraced":
                        anchor = mapping
                        shared = item
                cuts = _limits(edits, check, values[1], limits)
                threshold = [record(anchor, k, reports) for k in cuts]
                alternatives = _readings(edits, check, limit, limits)
                changed = [
                    record(anchor, limit, {**reports, anchor[target]: alternatives[k]})
                    for k in (0, 2)
                ]
                yield {
                    "assignment": tuple(assignment),
                    "threshold": (shared, *threshold),
                    "reading": (shared, *changed),
                    "joint": (*assignment, *threshold, *changed),
                }


def triples(split, variation="assignment"):
    """Inspect a single edit. Supply only the prompt and claim to a reviewer."""
    if variation not in ("assignment", "threshold", "reading"):
        raise ValueError("Choose assignment, threshold or reading.")
    for group in _records(split):
        yield group[variation]


def evaluate(split, predict, *, reviewer=None, variation="joint"):
    """Run two stateless reviews per record. The primary score requires all seven."""
    if variation not in ("joint", "assignment", "threshold", "reading"):
        raise ValueError("Unknown variation.")
    jobs = [(i, w) for i, group in enumerate(_records(split)) for w in group[variation]]
    Random("claim-pairs-v1:schedule:" + split).shuffle(jobs)
    scores = defaultdict(Counter)
    correct = defaultdict(list)
    matrix = {s: dict.fromkeys((*_STATUSES, "unresolved"), 0) for s in _STATUSES}
    for i, w in jobs:
        report = trace_ideas(w["prompt"], [w["claim"]], predict, reviewer=reviewer)
        row = report["claims"][0]
        expected = w["status"]
        matrix[expected][row["status"]] += 1
        status = row["status"] == expected
        exact = status and row["sources"] == w["sources"]
        evidence = expected != "untraced"
        family = w["family"]
        correct[family, i].append(exact)
        scores[family].update(
            worlds=1,
            calls=report["requests"],
            status_correct=int(status),
            unresolved=int(row["status"] == "unresolved"),
            needs_evidence=int(evidence),
            exact_evidence=int(evidence and exact),
        )
    for (family, _), outcomes in correct.items():
        if variation == "joint":
            scores[family].update(cases=1, strict_cases=int(all(outcomes)))
        else:
            scores[family].update(triples=1, strict_triples=int(all(outcomes)))
    overall = Counter()
    for totals in scores.values():
        overall.update(totals)
    return {"overall": dict(overall), "families": dict(scores), "confusion": matrix}
