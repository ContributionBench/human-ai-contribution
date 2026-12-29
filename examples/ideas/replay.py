"""Recompute all results, without model calls, from the repository root."""

import json
import random
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import fmean

from contributionbench import (
    contrast_from_losses,
    test_decision,
    trace_ideas,
    trace_uptake,
)

from .design import ARMS, FAMILIES, MODELS, cases, idea_input
from .requests import requests, single_index
from .writing import VARIANTS, stories

ROOT = Path(__file__).parent
EVALUATORS = ("q25", "q3", "smol")


def data(path):
    return json.loads((ROOT / path).read_text(encoding="utf8"))


def labels(rows):
    inputs = {(case, kind) for case, kind, _ in requests()}
    expected = {(m, *i) for m in MODELS for i in inputs}
    results = {(m, c, k): reply for m, c, k, reply, *_ in rows}
    if len(results) != len(rows) or set(results) != expected:
        raise ValueError("Missing, repeated or unexpected responses")
    return results


def read_decision(c, m, codes):
    it = iter(codes[m, c["id"], k] for k in ARMS)
    case = {k: c[k] for k in ("id", "question", "choices", "arms")}
    return test_decision(case, lambda p: next(it))


def read_claims(c, m, codes, *, single=False):
    prefix = "single" if single else "review"
    it = iter(codes[m, c["id"], prefix + str(i)] for i in range(2))
    prompt, claims = idea_input(c)
    order = c["order"]
    if single:
        order = [single_index(c)]
        claims = [c["claims"][order[0]]["text"]]
    result = trace_ideas(prompt, claims, lambda p: next(it))
    return [claim for _, claim in sorted(zip(order, result["claims"]))]


def grade_claims(totals, claim, expected, family):
    refs = set(claim["sources"])
    need = {2} if family in ("sequence", "debtor") else {1, 2}
    first = claim["reviews"][0] or {}
    correct = claim["status"] == expected
    resolved = claim["status"] != "unresolved"
    totals.update(
        dict(
            n=1,
            correct=int(correct),
            resolved=int(resolved),
            wrong=int(resolved and not correct),
            first_correct=int(first.get("status") == expected),
            first_coverage=int(
                first.get("status") in ("supported", "contradicted", "untraced")
            ),
            needs_citation=int(expected != "untraced"),
            grounded=int(expected != "untraced" and correct and refs >= need),
            **{claim["reason"]: 1},
        )
    )
    if expected == "contradicted":
        totals["false_support"] += int(claim["status"] == "supported")


def hosted(codes):
    summary = {}
    for model in MODELS:
        claims, single, decisions = Counter(), Counter(), Counter()
        for c in cases():
            r = read_decision(c, model, codes)
            decisions.update(n=1, invalid=r["invalid"], correct=r["correct"])
            decisions.update(
                {
                    k: int(r[k])
                    for k in (
                        "paired_correct",
                        "controls_stable",
                        "abstained",
                        "passed",
                    )
                }
            )
            decisions.update(
                {k + "_correct": v["correct"] for k, v in r["arms"].items()}
            )
            for output, source in zip(
                read_claims(c, model, codes), c["claims"], strict=True
            ):
                grade_claims(claims, output, source["expected"], c["family"])
            i = single_index(c)
            if i is not None:
                (row,) = read_claims(c, model, codes, single=True)
                grade_claims(single, row, c["claims"][i]["expected"], c["family"])
        summary[model] = {"claims": claims, "single": single, "decisions": decisions}
    return summary


def win(d):
    return 1.0 if d > 0 else 0.0 if d < 0 else 0.5


def contrast(pairs):
    return contrast_from_losses([{"id": "choice", "weight": 1, "pairs": pairs}])


def metrics(pairs):
    a = contrast(pairs)
    b = contrast([{k: v[::-1] for k, v in r.items()} for r in pairs])
    first = a["units"][0]["pairs"][0]
    return {
        "contrast": win(a["contrast"]),
        "original": win(a["weighted"] - b["weighted"]),
        "pooled": win(a["pooled"] - b["pooled"]),
        "delta_nats": win(a["target_delta_nats"] - a["foil_delta_nats"]),
        "full_only": win(sum(r["prompt"][1] - r["prompt"][0] for r in pairs)),
        "contrast_first": win(first["contrast"]),
        "original_first": win(first["target_gain"] - first["foil_gain"]),
        "disagree": bool(a["disagreeing_units"]),
        "positive_target": a["weighted"] > 0,
        "positive_foil": b["weighted"] > 0,
        "both_signs_original": a["weighted"] > 0 and b["weighted"] < 0,
        "both_signs_contrast": a["contrast"] > 0 and b["contrast"] < 0,
    }


def average(rows):
    return {k: round(fmean(r[k] for r in rows), 8) for k in rows[0]}


def paired_ci(diffs):
    # Same resampled indices across evaluators and both methods.
    rng = random.Random(40096)
    draws = 5000
    strata = [diffs[i : i + 12] for i in range(0, len(diffs), 12)]
    dist = sorted(
        sum(sum(rng.choices(row, k=12)) for row in strata) / len(diffs)
        for _ in range(draws)
    )
    # Central 95% interval, using the nearest-rank empirical percentiles.
    return [round(dist[ceil(p * draws) - 1], 8) for p in (0.025, 0.975)]


def local(observations):
    ids = [c["id"] for c in cases()]
    values = {}
    for model in EVALUATORS:
        rows = observations[model]["rows"]
        if [r["id"] for r in rows] != ids or any(len(r["pairs"]) != 2 for r in rows):
            raise ValueError("Invalid local measurements")
        values[model] = [metrics(r["pairs"]) for r in rows]
    by_case = [average(list(row)) for row in zip(*values.values(), strict=True)]
    diffs = [r["contrast"] - r["original"] for r in by_case]
    return {
        "overall": average([r for group in values.values() for r in group]),
        "difference_ci": paired_ci(diffs),
        "evaluators": {k: average(v) for k, v in values.items()},
        "families": {
            f: average(by_case[i * 12 : i * 12 + 12]) for i, f in enumerate(FAMILIES)
        },
        "without_debt": average(by_case[12:]),
    }


def fiction(saved):
    rows = {(m, c, a, k): text for m, c, a, k, text, *_ in saved}
    tasks = list(stories())
    required = {
        (r["writer"], r["id"], r["arm"], s)
        for r in tasks
        for s in ("draft", "review0", "review1")
    }
    if set(rows) != required or len(rows) != len(saved):
        raise ValueError("Missing, repeated or unexpected story data")
    totals = {
        v: {k: Counter() for k in ("transfer", "setting", "landmark")} for v in VARIANTS
    }
    for r in tasks:
        key = (r["writer"], r["id"], r["arm"])
        replies = iter(rows[key + (s,)] for s in ("review0", "review1"))
        report = trace_uptake(
            r["ideas"], rows[key + ("draft",)], lambda p, votes=replies: next(votes)
        )
        for item in report["ideas"]:
            totals[r["arm"]][item["id"]][item["status"]] += 1
    return totals


def results():
    return {
        "hosted": hosted(labels(data("observations.json"))),
        "local": local(data("local-losses.json")),
        "writing": fiction(data("stories.json")),
    }


if __name__ == "__main__":
    report = results()
    print(json.dumps(report, indent=2, ensure_ascii=True, sort_keys=True))
    if report != data("results.json"):
        raise SystemExit("Mismatch with archived results")
