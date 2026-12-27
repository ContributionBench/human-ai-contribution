"""Evaluate the decision forecast on a fresh set. Fit controls on old cases only."""

import json
from collections import Counter, defaultdict
from math import fsum
from random import Random
from statistics import fmean

from . import design, transfer
from .calibration import _solve
from .replay import (
    STRONG,
    TERRA,
    _forecast,
    _measure,
    _reviews,
    _status,
    _transition,
    index,
    load,
)

WRITERS = design.MODELS[:2]
FITS = ("fit_review", "fit_probe", "fit_hard")


def _row(obs, c, votes, writer, world):
    prob = _measure(c, obs, writer, world, True)
    initial = _measure(c, obs, writer, world, False)
    sol, astra = (_forecast(votes, world, (guide,)) for guide in STRONG)
    review = (sol + astra) / 2
    p = prob["shift"] or 0.0
    x = [1, sol, astra]
    return (
        {
            "fit_review": x,
            "fit_probe": x + [p],
            "fit_hard": x + [prob["hard"]],
        },
        {
            "probe": p,
            "review": review,
            "zero": 0,
            "hard": prob["hard"],
            "cutoff": initial["shift"] or 0.0,
            "half_review": review / 2,
            "astra": astra,
            "mixture": (review + p) / 2,
        },
        prob["held"],
        prob["shift"] is not None,
        initial["shift"] is not None,
    )


def fit(dev):
    # Use only the first 160 pairs. The second schedule never enters this function.
    data = defaultdict(list)
    for c in design.cases():
        votes = _reviews(c, dev, STRONG)
        for m in WRITERS:
            for w in design.WORLDS[1:]:
                rows, _, y, _, _ = _row(dev, c, votes, m, w)
                for k, x in rows.items():
                    data[m, k].append(x + [y])

    def ols(a):
        cols = list(zip(*a))
        system = [[fsum(i * j for i, j in zip(x, y)) for y in cols] for x in cols[:-1]]
        return _solve(system, penalty=0)

    return {m: {k: ols(data[m, k]) for k in FITS} for m in WRITERS}


def _intervals(groups):
    # Paired losses, keeping both writers and both updates together.
    def gains(row):
        return (
            row["review"] - row["probe"],
            row["zero"] - row["probe"],
            row["fit_review"] - row["probe"],
            row["hard"] - row["probe"],
            row["fit_review"] - row["fit_probe"],
        )

    keys = (
        "review_minus_probe",
        "zero_minus_probe",
        "fit_review_minus_probe",
        "hard_minus_probe",
        "fit_review_minus_fit_probe",
    )
    rng = Random(transfer.SEED)
    blocks = [list(map(gains, g)) for g in groups]
    raw = [r for g in blocks for r in g]
    draws = [[] for _ in keys]
    for _ in range(10000):
        sample = [rng.choice(g) for g in blocks for _ in g]
        for a, x in zip(draws, zip(*sample)):
            a.append(fmean(x))
    result = {}
    for key, est, col in zip(keys, zip(*raw), draws):
        col.sort()
        result[key] = [fmean(est), col[250], col[9749]]
    return result


def results(dev, rows):
    plan = transfer.schedule()
    if (
        design.digest(json.dumps(plan, separators=(",", ":")))
        != "eca78f6c80f2972c3727e326a9bdcdc1a0544d89d44f16404ce544489ffbcffc"
    ):
        raise ValueError("Transfer schedule mismatch")
    obs, usage = index(rows, plan=plan)
    weights = fit(dev)
    stats = Counter()
    errors = defaultdict(lambda: defaultdict(list))
    pairs = {f: [] for f in transfer.FAMILIES}
    seen = set()
    for c in transfer.cases():
        # Exploratory sensitivity. Ignore the reference ID and order of updates.
        base = c["facts"]["base"]
        rule = base.split(" File reference ")[0]
        signature = (
            rule,
            tuple(sorted(c["facts"][w][len(base) :] for w in design.WORLDS[1:])),
        )
        new = signature not in seen
        seen.add(signature)
        votes = _reviews(c, obs, STRONG)
        stats["invalid_reviews"] += sum(v is None for v in votes.values())
        decisions = defaultdict(set)
        losses = defaultdict(list)
        for w in design.WORLDS[1:]:
            strict = _transition(votes, w, STRONG)
            sol, astra = STRONG

            def yes(g, w=w, votes=votes):
                return (
                    _status(votes["base", g]) == "untraced"
                    and _status(votes[w, g]) == "supported"
                )

            for k, flag in [
                ("strict", strict),
                ("sol", yes(sol)),
                ("astra", yes(astra)),
            ]:
                decisions[k].update([w] if flag else [])
            for m in WRITERS:
                xs, preds, y, available, cutoff = _row(obs, c, votes, m, w)
                stats[m + " available"] += available
                stats[m + " cutoff available"] += cutoff
                if m == TERRA:
                    fallback = preds["probe"] > 0 if strict is None else strict
                    decisions["fallback"].update([w] if fallback else [])
                for k, x in xs.items():
                    val = fsum(a * b for a, b in zip(x, weights[m][k], strict=True))
                    preds[k] = max(-1, min(1, val))
                for name, p in preds.items():
                    loss = abs(y - p)
                    losses[name].append(loss)
                    if new:
                        errors["distinct"][name].append(loss)
                    for sub in ("overall", m, c["family"]):
                        errors[sub][name].append(loss)
        for k, selected in decisions.items():
            stats[k + " pair"] += int(selected == {c["supported"]})
            stats[k + " true"] += int(c["supported"] in selected)
            stats[k + " false"] += int(bool(selected - {c["supported"]}))
        pairs[c["family"]].append({k: fmean(a) for k, a in losses.items()})
    return {
        "usage": usage,
        "counts": {**stats, "distinct_pairs": len(seen)},
        "paired": _intervals(pairs.values()),
        "mae": {
            key: {name: fmean(a) for name, a in table.items()}
            for key, table in errors.items()
        },
        "development_coefficients": weights,
    }


if __name__ == "__main__":
    development, _ = index(load("observations.json"))
    report = results(development, load("transfer.json"))
    print(json.dumps(report, indent=2, sort_keys=True))
    if report != load("transfer-results.json"):
        raise SystemExit("Fresh test mismatch")
