"""Compare matched support transitions with positive H_TR across evaluators."""

import json
from collections import Counter

from contributionbench import evidence_htr, trace_ideas

from .bridge import REVIEWERS, tasks
from .design import MODELS, cases
from .replay import EVALUATORS, data


def review(c, variant, text, arm, codes, reviewers=REVIEWERS):
    replies = iter(codes[m, c["id"], variant + "-" + arm["id"]] for m in reviewers)
    return trace_ideas(arm["text"], [text], lambda _: next(replies))


def check(rows, losses, reviewers=REVIEWERS):
    codes = {(m, c, key): reply for m, c, key, reply, *_ in rows}
    if len(rows) != len(codes) or set(codes) != {
        (reviewers[REVIEWERS.index(m)], c, key) for m, c, key, _ in tasks()
    }:
        raise ValueError("Missing, duplicate or unexpected evidence votes.")
    results = {}
    for variant, j in (("left", 0), ("right", 1)):
        totals = {m: Counter() for m in EVALUATORS}
        labels = Counter()
        for i, c in enumerate(cases()):
            text = c["pairs"][0][j]
            base = review(c, variant, text, c["arms"][-1], codes, reviewers)
            full = review(c, variant, text, c["arms"][0], codes, reviewers)
            for m in EVALUATORS:
                sample = losses[m]["rows"][i]
                if sample["id"] != c["id"]:
                    raise ValueError("Mismatched losses.")
                r = sample["pairs"][0]
                unit = {
                    "id": "choice",
                    "weight": 1,
                    "text": text,
                    "reference_nats": r["reference"][j],
                    "prompt_nats": r["prompt"][j],
                }
                report = evidence_htr([unit], base, full)
                row = report["units"][0]
                if m == EVALUATORS[0]:
                    labels[row["part"]] += 1
                totals[m].update(
                    n=1,
                    positive=int(row["gain"] > 0),
                    reviewed_positive=int(report["parts"]["new_support"] > 0),
                )
        results[("true", "reversal")[j]] = {"transitions": labels, "evaluators": totals}
    return results


def results():
    losses = data("local-losses.json")
    return {
        "luna_terra": check(data("bridge-votes.json"), losses),
        "sol_astra": check(data("bridge-strong.json"), losses, MODELS[2:]),
    }


if __name__ == "__main__":
    report = results()
    print(json.dumps(report, indent=2, sort_keys=True))
    if report != data("bridge-results.json"):
        raise SystemExit("Evidence result mismatch")
