"""Post-hoc disclosure choices on the archived numeric tables, with no model calls."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from statistics import fmean

from research.replication import replay as data


def best(values):
    """Return the entire set of exact maximizers, before looking at outcomes."""
    peak = max(values.values())
    return tuple(a for a, v in values.items() if v == peak)


def fixed(base, row, weights):
    """Original raw_full and graded H_TR. The CSV has eight decimal places."""
    b, c = ([round(x * 10**8) for x in line] for line in (base, row))
    pooled = 1 - Fraction(sum(c), sum(b))
    htr = sum(w * (1 - Fraction(c[i], b[i])) for i, w in enumerate(weights)) / 6
    return pooled, htr


def freeze(bits, losses, budget):
    """Read only the first all-hidden correctness vector and fixed-target NLLs."""
    if type(budget) is not int or budget not in (1, 2):
        raise ValueError("Choose exactly one or two decision fields.")
    arms = tuple(a for a in data.ARMS if a % 2 == 0 and a.bit_count() == budget)
    plan = {}
    for case, weights in product(data.CASES, data.ROLES):
        fixed_choices = {"uniform": arms}
        priority = {
            a: sum(w * v for w, v in zip(weights, data.VISIBLE[a])) for a in arms
        }
        fixed_choices["priority"] = best(priority)
        for e, model in enumerate(data.EVALUATORS):
            scores = {
                a: fixed(losses[case, e, 0], losses[case, e, a], weights) for a in arms
            }
            for k, name in enumerate(("raw_full", "graded_htr")):
                fixed_choices[f"{model}.{name}"] = best({a: scores[a][k] for a in arms})
        for writer in data.WRITERS:
            hidden = bits[case, writer, 0][0]
            probe = {
                a: sum(
                    w * v * (1 - y) for w, v, y in zip(weights, data.VISIBLE[a], hidden)
                )
                for a in arms
            }
            plan[case, writer, weights] = {**fixed_choices, "hidden_probe": best(probe)}
    return plan


def evaluate(plan, bits):
    """Read only draw two. Give equal probability to each tied top choice."""
    totals, ties = defaultdict(Counter), Counter()
    for (case, writer, weights), choices in plan.items():
        points = {
            a: sum(w * y for w, y in zip(weights, bits[case, writer, a][1]))
            for a in choices["uniform"]
        }
        for name, arms in choices.items():
            ties[name] += len(arms) > 1
            utility = fmean(points[a] for a in arms) / sum(weights)
            totals[name][case, writer] += utility / len(data.ROLES)

    result = {}
    for name, table in totals.items():
        delta = [
            fmean(table[i, j] - totals["priority"][i, j] for j in data.WRITERS)
            for i in data.CASES
        ]
        stats = data.describe(delta)
        result[name] = {
            "accuracy": fmean(table.values()),
            "ties": ties[name],
            "minus_priority": stats["mean"],
            "paired95": stats["bootstrap95"],
            "by_writer": {
                key: fmean(table[i, j] for i in data.CASES)
                for j, key in enumerate(data.WRITER_KEYS)
            },
        }
    return result


def main():
    bits, losses = data.load()
    for k in (1, 2):
        plan = freeze(bits, losses, k)
        print(
            f"Post-hoc, {k} disclosed. Draw-two accuracy and difference vs priority (pp)."
        )
        print(
            f"{'Policy':20}  Accuracy  Difference    Paired 95% range   Ties / {len(plan)}"
        )
        for name, r in evaluate(plan, bits).items():
            lo, hi = r["paired95"]
            print(
                f"{name:20}  {r['accuracy']:8.2%}  {100 * r['minus_priority']:+10.2f}   "
                f"[{100 * lo:+7.2f}, {100 * hi:+7.2f}]   {r['ties']:5}"
            )


if __name__ == "__main__":
    main()
