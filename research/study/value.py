"""Fixed-target rankings against separately generated executable decisions."""

import gzip
import json
import math
import tempfile
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
from statistics import fmean

import design
import greedy_units
import metrics
import observations as obs
import roles
import unit_archive

WRITERS = "MLTS"
ARMS = tuple(sorted(m + d for m in design.MASKS for d in "01"))
PAIRS = list(combinations(ARMS, 2))
PRIMARY = [
    (a, b) for a, b in PAIRS if a[:3] != b[:3] and a[:3].count("1") == b[:3].count("1")
]
assert len(PRIMARY) == 24
ORIENTATIONS = roles.ROLES
REF = "0000"
MAIN = "graded_htr"


def sign(delta, margin=0):
    return int(delta > margin) - int(delta < -margin)


def direction(a, b, margin):
    return None if a is None or b is None else sign(a - b, margin)


def points(acts, t):
    return tuple(int(a == b) for a, b in zip(acts, t, strict=True))


def outcomes(c, rows):
    truth = tuple(p["truth"] for p in c["parts"])
    bits = {}
    stats = Counter()
    for arm in ARMS:
        row = rows[c["id"] + "." + arm]
        choices = obs.action_bits(row)
        bits[arm] = points(choices, truth)
        strict = obs.valid_ticket(row)
        stats["n"] += 1
        stats["readable"] += int(None not in choices)
        stats["format"] += int(strict is not None)
        stats["receipt_specified_correct"] += int(
            arm[-1] == "1" and strict == c["receipt"]
        )
        stats["resolved"] += sum(x is not None for x in choices)
        for j, bit in enumerate(bits[arm]):
            stats["known" if arm[j] == "1" else "hidden"] += bit
        stats["accuracy_sum_" + arm[:3]] += sum(bits[arm])
        stats["correct_" + arm[3]] += sum(bits[arm])
        if arm == "1111":
            stats["exact_target"] += int(
                row["text"] == design.anchor(c)["target"] and row["end"] == "stop"
            )
    return bits, stats


def weighted(t, w):
    return sum(x * y for x, y in zip(t, w, strict=True))


def pred_table(row):
    loss = row["unit_losses"]
    return {
        w: {a: metrics.predict(loss[REF], loss[a], w, a[:3]) for a in ARMS}
        for w in ORIENTATIONS
    }


def subset(a, b, w):
    n, m = a[:3], b[:3]
    if n == m:
        return ("all", "receipt_only")
    overlap = weighted(map(int, n), w) == weighted(map(int, m), w)
    if n.count("1") == m.count("1"):
        return (
            "all",
            "primary",
            "same_receipt" if a[3] == b[3] else "mixed_receipt",
            "one" if n.count("1") == 1 else "two",
        )
    if overlap:
        return ("all", "equal_priority")
    return ("all",)


def case_scores(predictions, observed, margin=0.02, details=True):
    # Accumulate integer signed utilities first. A tie receives exactly one half.
    writers = tuple(observed)
    methods = metrics.METHODS
    totals = defaultdict(lambda: [0] * len(methods))
    ns = Counter()
    per_writer = {g: [0] * len(methods) for g in writers}
    pred_ties = Counter()
    omissions = Counter()
    actual_ties = trials = 0
    role_results = []
    for a, b in PAIRS if details else PRIMARY:
        primary = (a, b) in PRIMARY
        chosen = []
        for w in ORIENTATIONS:
            x, y = predictions[w][a], predictions[w][b]
            ranks = [direction(x[m], y[m], margin) for m in methods]
            truth = [
                sign(weighted(o[a], w) - weighted(o[b], w)) for o in observed.values()
            ]
            if primary:
                chosen.append(ranks[methods.index(MAIN)])
                actual_ties += truth.count(0)
                trials += len(truth)
                for ix, m in enumerate(methods):
                    p = ranks[ix]
                    if p is None:
                        omissions[m] += 1
                    elif p == 0:
                        pred_ties[m] += 1
                    elif p:
                        for gen, t in zip(writers, truth, strict=True):
                            per_writer[gen][ix] += p * t
            c = sum(truth)
            for label in subset(a, b, w) if details else ("primary",):
                v = totals[label]
                ns[label] += len(truth)
                if c:
                    for ix, s in enumerate(ranks):
                        if s:
                            v[ix] += s * c
        if details and primary:
            for o in observed.values():
                role_results.append(roles.pair(o[a], o[b], chosen))

    def tab(vals, n):
        return {m: 0.5 + 0.5 * v / n for m, v in zip(methods, vals, strict=True)}

    result = {k: tab(v, ns[k]) for k, v in totals.items()}
    by = {g: tab(v, trials // len(writers)) for g, v in per_writer.items()}
    obs.valid(trials == 24 * 6 * len(writers), "primary pair count")
    for m in methods:
        obs.valid(
            math.isclose(
                fmean(d[m] for d in by.values()), result["primary"][m], abs_tol=1e-12
            ),
            "aggregate mismatch",
        )
    return result, by, pred_ties, omissions, actual_ties, trials, role_results


def evaluate(losses, cases, observed):
    tables = defaultdict(dict)
    rates = defaultdict(dict)
    exact = {}
    un = Counter()
    tied = Counter()
    role_values = []
    n = t = 0
    for c, row in zip(cases, losses, strict=True):
        cid = c["id"]
        obs.valid(row["id"] == cid, "evaluator order")
        pred = pred_table(row)
        values, by, pt, na, at, nt, roles_seen = case_scores(pred, observed[cid])
        for sub, x in values.items():
            tables[sub][cid] = x
        for m, x in by.items():
            rates[m][cid] = x
        tied.update(pt)
        un.update(na)
        n += nt
        t += at
        role_values.extend(roles_seen)
        exact[cid] = case_scores(pred, observed[cid], 0.0, False)[0]["primary"]

    def roll(group):
        return {m: fmean(d[m] for d in group.values()) for m in metrics.METHODS}

    primary = tables["primary"]
    contrast = {
        m: obs.describe({k: v[MAIN] - v[m] for k, v in primary.items()})
        for m in metrics.METHODS
        if m != MAIN
    }
    role_result = roles.summarize(role_values)
    obs.valid(math.isclose(role_result["utility"], roll(primary)[MAIN]), "role replay")
    return {
        "utility": {k: roll(v) for k, v in tables.items()},
        "zero_margin": roll(exact),
        "htr_minus": contrast,
        "by_writer": {k: roll(v) for k, v in rates.items()},
        "htr": obs.describe({k: v[MAIN] for k, v in primary.items()}),
        "by_family": {
            f: roll({k: primary[k] for k in g}) for f, g in obs.blocks(primary).items()
        },
        "primary_count_including_roles": n,
        "target_ties": t,
        "predictions_per_method": len(cases) * 144,
        "omitted": dict(un),
        "ties": dict(tied),
        "roles": role_result,
    }


def format_stats(d):
    n = d["n"]
    return {
        "counts": dict(d),
        "known_accuracy": d["known"] / (1.5 * n),
        "hidden_accuracy": d["hidden"] / (1.5 * n),
        "receipt_accuracy_effect": (d["correct_1"] - d["correct_0"]) / (1.5 * n),
        "all_revealed": d["accuracy_sum_111"] / (3 * n / 8),
        "none_revealed": d["accuracy_sum_000"] / (3 * n / 8),
    }


def likelihood_summary(records):
    u = [r["unit_losses"] for r in records]
    out = {
        "base_means": [fmean(r[REF][i] for r in u) for i in range(4)],
        "receipt_share": fmean(r[REF][3] / sum(r[REF]) for r in u),
        "minimum_B": min(min(r[REF]) for r in u),
    }
    distribution = defaultdict(list)
    for row in records:
        pred = pred_table(row)
        for mask, w in product(design.MASKS, ORIENTATIONS):
            a, b = pred[w][mask + "0"], pred[w][mask + "1"]
            for m in (
                "raw_full",
                "graded_htr",
                "positive_support_raw",
                "uniform_semantic",
                "binary_htr",
            ):
                if a[m] is not None and b[m] is not None:
                    distribution[m].append(b[m] - a[m])
    out["receipt_prediction_shift"] = {
        m: {
            "signed": fmean(v),
            "absolute": fmean(abs(x) for x in v),
            "above_margin": fmean(abs(x) > 0.02 for x in v),
            "n": len(v),
        }
        for m, v in distribution.items()
    }
    return out


def external_controls(cases, observed):
    """Exploratory cross-model baselines. Target generator's choices never enter predictions."""
    methods = ["other_majority", "other_mean", "other_baseline", "solver_prior"]
    scores = defaultdict(dict)
    for case in cases:
        cid = case["id"]
        obs_by = observed[cid]
        sums = defaultdict(list)
        for writer, answers in obs_by.items():
            p = {
                a: [
                    fmean(v[a][j] for m, v in obs_by.items() if m != writer)
                    for j in range(3)
                ]
                for a in ARMS
            }
            for w in ORIENTATIONS:
                pred = {
                    a: {
                        "other_mean": weighted(p[a], w) / 6,
                        "other_majority": weighted((x > 0.5 for x in p[a]), w) / 6,
                        "other_baseline": weighted(
                            (
                                (1 - x) * int(b)
                                for x, b in zip(p[REF], a[:3], strict=True)
                            ),
                            w,
                        )
                        / 6,
                        "solver_prior": weighted(map(int, a[:3]), w) / 12,
                    }
                    for a in ARMS
                }
                for a, b in PRIMARY:
                    s = sign(weighted(answers[a], w) - weighted(answers[b], w))
                    for m in methods:
                        sums[m].append(
                            0.5 + 0.5 * s * direction(pred[a][m], pred[b][m], 0.02)
                        )
        for m, v in sums.items():
            scores[m][cid] = fmean(v)
    return {k: obs.describe(v) for k, v in scores.items()}


def make_observed(raw, cases):
    result = {}
    summary = defaultdict(Counter)
    for c in cases:
        result[c["id"]] = {}
        for m, replies in raw.items():
            outcome, stats = outcomes(c, replies)
            summary[m].update(stats)
            result[c["id"]][m] = outcome
    return result, {k: format_stats(v) for k, v in summary.items()}


def replay():
    hosted = obs.panel_data("value", design.requests())
    cases = design.cases()
    observed, stats = make_observed(hosted, cases)
    out = {
        "usage": obs.usage(hosted),
        "outcomes": stats,
        "evaluators": {},
        "transfer_controls": external_controls(cases, observed),
    }
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        anchor_path = folder / "anchors.json"
        anchor_path.write_bytes(obs.encode([design.anchor(c) for c in cases]))
        for model in ("q3", "q25", "smol"):
            path = folder / (model + ".jsonl.gz")
            path.write_bytes(obs.read_member("traces/" + path.name))
            header, records = unit_archive.read(path, anchor_path)
            obs.valid(header["model"] == model, "checkpoint")
            out["evaluators"][model] = evaluate(records, cases, observed)
            out["evaluators"][model]["likelihood"] = likelihood_summary(records)
            if model == "q3":
                rows, src, fx = greedy_units.schedule(anchor_path, path)
                receipt, blob = greedy_units.verify(
                    gzip.decompress(obs.read_member("local/q3_generated.jsonl.gz")),
                    rows,
                    src,
                    fx,
                )
                obs.valid(
                    blob == obs.read_member("local/q3_replies.json"), "local export"
                )
                obs.valid(
                    receipt
                    == json.loads((obs.ROOT / "q3_greedy_receipt.json").read_bytes()),
                    "local greedy receipt",
                )
                qrows = json.loads(blob)
                d = {
                    r["id"]: {
                        "text": r["text"],
                        "end": "stop" if r["completed"] else "length",
                    }
                    for r in qrows
                }
                obs.valid(len(d) == len(qrows) == 1536, "Q3 coverage")
                local, desc = make_observed({"q3": d}, cases)
                out["same_checkpoint"] = {
                    "outcomes": desc,
                    "evaluation": evaluate(records, cases, local),
                }
    return out


if __name__ == "__main__":
    obs.dump(replay())
