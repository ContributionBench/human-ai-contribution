"""Exploratory disclosure rankings, with no model execution or fitted predictor."""

import math
import tempfile
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from statistics import fmean

import design
import observations as obs
import repeat
import unit_archive
import value


METHODS = ("raw_full", "graded_htr", "graded_information", "positive_support_raw", "solver_prior")
KINDS = ("shapley", "leave_one_out")
GROUPS = {
    "decision": tuple(combinations(range(3), 2)),
    "receipt": tuple((i, 3) for i in range(3)),
}
FIXED = (3, 2, 1)
MARGIN = 0.02
FULL = "1111"
BASE = "0000"
MASKS = frozenset(value.ARMS)
EDGES = tuple(
    tuple(
        (a, a[:i] + "1" + a[i + 1:], (3, 1, 1, 3)[a.count("1")])
        for a in value.ARMS if a[i] == "0"
    )
    for i in range(4)
)
DROPS = tuple(FULL[:i] + "0" + FULL[i + 1:] for i in range(4))


def allocations(game):
    """Exhaust all eight predecessor sets per field. Preserve exact utility ties."""
    obs.valid(set(game) == MASKS, "require exactly 16 masks")
    obs.valid(
        all(x is None or (type(x) in (int, float, Fraction) and math.isfinite(x))
            for x in game.values()),
        "invalid game value",
    )
    g = {a: None if x is None else Fraction(x) for a, x in game.items()}
    loo = tuple(
        g[FULL] - g[a] if g[FULL] is not None and g[a] is not None else None
        for a in DROPS
    )
    if any(x is None for x in g.values()):
        phi = (None,) * 4
    else:
        phi = tuple(
            sum(w * (g[b] - g[a]) for a, b, w in edges) / 12 for edges in EDGES
        )
        obs.valid(sum(phi) == g[FULL] - g[BASE], "efficiency check")
    return {"shapley": phi, "leave_one_out": loo}


def behavioral_shapley(answers, role):
    obs.valid(role in value.ORIENTATIONS and set(answers) == MASKS, "behavioral schedule")
    obs.valid(all(len(bits) == 3 and all(type(b) is int and b in (0, 1) for b in bits)
                  for bits in answers.values()), "correctness bits")
    utility = {mask: Fraction(value.weighted(bits, role), 6) for mask, bits in answers.items()}
    return allocations(utility)["shapley"]


def predicted(row):
    """No hosted choice enters this function. Scores use one fixed reference text."""
    obs.valid(set(row["unit_losses"]) == MASKS, "evaluator schedule")
    table = value.pred_table(row)
    return {
        w: {
            m: allocations({a: table[w][a][m] for a in value.ARMS})
            for m in METHODS
        }
        for w in value.ORIENTATIONS
    }


def brief(samples):
    d = obs.describe(samples)
    return {key: d[key] for key in ("mean", "bootstrap95", "omit_family")}


def targets(cases, first, second):
    """Compute within-writer, within-reader signs before averaging over either."""
    ids = {c["id"] for c in cases}
    obs.valid(len(ids) == len(cases) and ids == set(first) == set(second), "case alignment")
    prepared = {}
    paired = {g: {} for g in GROUPS}
    counts = {g: Counter() for g in GROUPS}
    for c in cases:
        cid = c["id"]
        obs.valid(set(first[cid]) == set(second[cid]) == set(value.WRITERS), "writer alignment")
        totals = Counter()
        prepared[cid] = {}
        for w in value.ORIENTATIONS:
            pairs = {
                writer: tuple(behavioral_shapley(obs_draw[cid][writer], w)
                              for obs_draw in (first, second))
                for writer in value.WRITERS
            }
            for group, fields in GROUPS.items():
                for i, j in fields:
                    sums = [0, 0]
                    for x, y in pairs.values():
                        s, t = value.sign(x[i] - x[j]), value.sign(y[i] - y[j])
                        sums[0] += s
                        sums[1] += t
                        counts[group]["comparisons"] += 1
                        counts[group]["first_ties"] += int(s == 0)
                        counts[group]["second_ties"] += int(t == 0)
                        counts[group]["opposed"] += int(s * t == -1)
                        totals[group] += s * t
                    prepared[cid][w, i, j] = tuple(sums)
        for group, fields in GROUPS.items():
            n = len(fields) * len(value.ORIENTATIONS) * len(value.WRITERS)
            paired[group][cid] = 0.5 + 0.5 * totals[group] / n
    return prepared, {
        g: {**counts[g], **brief(paired[g])} for g in GROUPS
    }


def evaluate(cases, records, observed):
    """Score directions separately in each draw. Keep a case as the bootstrap unit."""
    obs.valid(len(cases) == len(observed) > 0, "case coverage")
    per_case = {group: {} for group in GROUPS}
    totals = {g: Counter() for g in GROUPS}
    for case, row in zip(cases, records, strict=True):
        cid = case["id"]
        obs.valid(cid == row["id"] and cid in observed, "evaluator order")
        ranks = predicted(row)
        for group, fields in GROUPS.items():
            sums = Counter()
            for w in value.ORIENTATIONS:
                for i, j in fields:
                    a, b = observed[cid][w, i, j]
                    for m in METHODS:
                        for kind in KINDS:
                            phi = ranks[w][m][kind]
                            rank = value.direction(phi[i], phi[j], MARGIN)
                            exact = value.direction(phi[i], phi[j], 0)
                            totals[group][kind, m, "unavailable"] += int(rank is None)
                            totals[group][kind, m, "ties"] += int(rank == 0)
                            sums["first", kind, m] += (rank or 0) * a
                            sums["second", kind, m] += (rank or 0) * b
                            sums["both", kind, m] += (rank or 0) * (a + b)
                            sums["zero_margin", kind, m] += (exact or 0) * (a + b)
                            if w == FIXED:
                                sums["fixed_321", kind, m] += (rank or 0) * (a + b)
            per_case[group][cid] = sums

    def report(group):
        rows = per_case[group]
        n = len(GROUPS[group]) * len(value.WRITERS)
        rotations = len(value.ORIENTATIONS)
        divisors = {"first": n * rotations, "second": n * rotations,
                    "both": 2 * n * rotations, "fixed_321": 2 * n, "zero_margin": 2 * n * rotations}

        def table(name):
            return {
                kind: {m: 0.5 + 0.5 * fmean(r[name, kind, m] for r in rows.values()) / divisors[name]
                       for m in METHODS}
                for kind in KINDS
            }

        def difference(left, right):
            return brief({
                cid: 0.5 * (r[("both",) + left] - r[("both",) + right]) / divisors["both"]
                for cid, r in rows.items()
            })

        return {
            **{name: table(name) for name in divisors},
            "shapley_minus_leave_one_out": {
                m: difference(("shapley", m), ("leave_one_out", m)) for m in METHODS
            },
            "shapley_htr_minus": {
                m: difference(("shapley", "graded_htr"), ("shapley", m))
                for m in METHODS if m != "graded_htr"
            },
            "predictions_per_method": len(rows) * len(GROUPS[group]) * rotations,
            **{metric: {
                kind: {m: totals[group][kind, m, metric] for m in METHODS}
                for kind in KINDS
            } for metric in ("unavailable", "ties")},
        }

    return {g: report(g) for g in GROUPS}


def replay():
    cases = design.cases()
    first, _ = value.make_observed(obs.panel_data("value", design.requests()), cases)
    second, _ = value.make_observed(repeat.load_second(), cases)
    observed, paired = targets(cases, first, second)
    out = {"repeatability": paired, "evaluators": {}}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        anchors = folder / "anchors.json"
        anchors.write_bytes(obs.encode([design.anchor(c) for c in cases]))
        for model in ("q3", "q25", "smol"):
            path = folder / (model + ".jsonl.gz")
            path.write_bytes(obs.read_member("traces/" + path.name))
            header, records = unit_archive.read(path, anchors)
            obs.valid(header["model"] == model, "checkpoint")
            out["evaluators"][model] = evaluate(cases, records, observed)
    return out


if __name__ == "__main__":
    obs.dump(replay())
