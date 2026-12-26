"""Exact role sensitivity for three binary decisions and all six (3,2,1) readers.

The response outcomes enter only as evaluation targets. For a fixed pair,
a predictor must supply its six directions without consulting those outcomes.
"""

from itertools import permutations, product
from math import fsum, isfinite

ROLES = tuple(permutations((3, 2, 1)))
KINDS = ("identical", "dominance", "swap", "two_vs_one")
EXCHANGES = ("opposed", "partial_opposed", "unchanged", "partial_aligned", "aligned")
_BITS = tuple(product((0, 1), repeat=3))


def _bits(values):
    v = tuple(values)
    if len(v) != 3 or any(type(x) not in (bool, int) or x not in (0, 1) for x in v):
        raise ValueError("Expected three resolved binary correctness fields")
    return tuple(map(int, v))


def _sign(x):
    return int(x > 0) - int(x < 0)


def _case(left, right):
    delta = tuple(a - b for a, b in zip(left, right, strict=True))
    truth = tuple(
        _sign(sum(a * w for a, w in zip(delta, r, strict=True))) for r in ROLES
    )
    if not any(delta):
        kind = "identical"
    elif 1 not in delta or -1 not in delta:
        kind = "dominance"
    elif 0 in delta:
        kind = "swap"
    else:
        kind = "two_vs_one"
    # On a swap, for each fixed weight of the unchanged field, orient
    # the role exchange so that the first reader values the gained bit more.
    exchanges = ()
    if kind == "swap":
        k = delta.index(0)
        exchanges = tuple(
            tuple(
                next(i for i, w in enumerate(ROLES) if w[k] == s and truth[i] == t)
                for t in (1, -1)
            )
            for s in (1, 2, 3)
        )
    return kind, truth, exchanges


_REGISTRY = {(x, y): _case(x, y) for x, y in product(_BITS, repeat=2)}


def registry():
    """All ordered target pairs, with reader indices in ROLES order."""
    return {
        "".join(map(str, x)) + ":" + "".join(map(str, y)): {
            "kind": kind,
            "truth": list(truth),
            "exchanges": [list(z) for z in exchanges],
        }
        for (x, y), (kind, truth, exchanges) in _REGISTRY.items()
    }


def _scores(n, correct_minus_wrong, shared, role):
    return {
        "utility": (n + correct_minus_wrong) / (2 * n),
        "shared_ceiling": (n + shared) / (2 * n),
        "role_ceiling": (n + role) / (2 * n),
        "gap": (role - shared) / (2 * n),
        "over_shared": (correct_minus_wrong - shared) / (2 * n),
    }


def pair(left, right, signs):
    """Evaluate one physical pair once. Positive means the left response wins.

    left and right are correctness bits in decision order, not A/B choices.
    signs uses ROLES order. None is unavailable and receives half credit.
    """
    kind, truth, swaps = _REGISTRY[_bits(left), _bits(right)]
    signs = tuple(signs)
    if len(signs) != 6 or any(
        x is not None and (type(x) not in (int, float) or x not in (-1, 0, 1))
        for x in signs
    ):
        raise ValueError("Expected six signed predictions or None, in ROLES order")
    pred = tuple(0 if v is None else int(v) for v in signs)
    results = tuple(p * t for p, t in zip(pred, truth, strict=True))
    positive, negative = truth.count(1), truth.count(-1)
    changes = tuple(pred[i] - pred[j] for i, j in swaps)
    return {
        "kind": kind,
        "positive": positive,
        "negative": negative,
        "ties": truth.count(0),
        "wins": results.count(1),
        "losses": results.count(-1),
        "prediction_ties": signs.count(0),
        "unavailable": signs.count(None),
        "both_tied": sum(p == 0 and t == 0 for p, t in zip(signs, truth, strict=True)),
        "exchange_counts": {
            name: changes.count(i - 2) for i, name in enumerate(EXCHANGES)
        },
        **_scores(6, sum(results), abs(positive - negative), positive + negative),
    }


def _summary(rows):
    if not rows:
        return None
    n = 6 * len(rows)
    counts = {
        key: sum(r[key] for r in rows)
        for key in (
            "positive",
            "negative",
            "ties",
            "wins",
            "losses",
            "prediction_ties",
            "unavailable",
            "both_tied",
        )
    }
    shared = sum(abs(r["positive"] - r["negative"]) for r in rows)
    role = n - counts["ties"]
    return {
        "pairs": len(rows),
        "reader_comparisons": n,
        "half_credit": n - counts["wins"] - counts["losses"],
        **counts,
        **_scores(n, counts["wins"] - counts["losses"], shared, role),
    }


def summarize(records):
    """Aggregate a sequence of pair() records. Do not repeat rows for the six roles."""
    records = list(records)
    if not records or any(r["kind"] not in KINDS for r in records):
        raise ValueError("Expected a nonempty sequence of pair results")
    groups = {label: [r for r in records if r["kind"] == label] for label in KINDS}
    by_kind = {k: _summary(v) for k, v in groups.items()}
    swaps = groups["swap"]
    return {
        **_summary(records),
        "by_kind": by_kind,
        "swap_fraction": len(swaps) / len(records),
        "varying_fraction": (len(swaps) + len(groups["two_vs_one"])) / len(records),
        "swap_utility": by_kind["swap"]["utility"] if swaps else None,
        "swap_exchanges": {
            name: sum(r["exchange_counts"][name] for r in swaps) for name in EXCHANGES
        },
    }


def graded_exchanges(left, right, unit_deltas, margin=0.02):
    """Full-support H_TR diagnostic. Supply left minus right unit gain for each decision.

    The fourth (receipt) unit has zero weight. This algebraic diagnostic
    does not replace archived scoring or classify unavailable coefficients.
    """
    x, y = _bits(left), _bits(right)
    kind, _, swaps = _REGISTRY[x, y]
    a = tuple(unit_deltas)
    if (
        kind != "swap"
        or len(a) != 3
        or any(type(v) not in (int, float) or not isfinite(v) for v in a)
    ):
        raise ValueError("Expected a swap with three finite unit differences")
    if type(margin) not in (int, float) or not isfinite(margin) or margin < 0:
        raise ValueError("Expected a nonnegative finite tie margin")
    i = next(j for j in range(3) if x[j] > y[j])
    j = next(j for j in range(3) if x[j] < y[j])
    k = 3 - i - j
    table = []
    for plus, minus in swaps:
        s = ROLES[plus][k]
        hi, lo = ROLES[plus][i], ROLES[plus][j]
        center = fsum(((6 - s) * a[i] / 12, (6 - s) * a[j] / 12, s * a[k] / 6))
        step = (hi - lo) * (a[i] - a[j]) / 12
        table.append(
            {
                "unchanged_weight": s,
                "positive_role_index": plus,
                "negative_role_index": minus,
                "midpoint": center,
                "half_shift": step,
                "strict_reversal": _sign(step)
                if abs(step) > abs(center) + margin
                else 0,
            }
        )
    return table
