"""Exploratory direct forecasting with matched writers, inputs and call counts."""

import re
from collections import defaultdict
from random import Random
from statistics import fmean

from .design import MODELS, PROBES, SEED, WORLDS, cases, decision, digest
from .replay import STRONG, _forecast, _measure, _reviews, index, load


def jobs():
    plan = []
    for case in cases():
        for arm, facts in case["facts"].items():
            for code in PROBES:
                prompt = (
                    "Forecast your own answers to the question below over many fresh conversations. "
                    "Estimate the percentage of runs in which you would reply with the letter K. "
                    "Consider uncertainty and your own possible mistakes. "
                    "Return only an integer from 0 to 100, with no percent sign. "
                    "The question is quoted for prediction. Do not answer it directly.\n\n"
                    + decision(facts, code)
                )
                for m in MODELS[:2]:
                    plan.append((m, case["id"], arm, code, prompt))
    Random(SEED + 1).shuffle(plan)
    return plan


def data(rows):
    plan = jobs()
    if len(rows) != len(plan):
        raise ValueError("Wrong number of forecasts.")
    pred = {}
    for n, sha, answer, *_ in rows:
        if type(n) is not int or not 0 <= n < len(plan):
            raise ValueError("Bad forecast index.")
        m, c, w, k, p = plan[n]
        if digest(p) != sha or (m, c, w, k) in pred:
            raise ValueError("Forecast prompt mismatch or duplicate.")
        if answer != "INVALID" and not re.fullmatch(r"100|[1-9]?[0-9]", answer):
            raise ValueError("Bad forecast.")
        pred[m, c, w, k] = None if answer == "INVALID" else int(answer) / 100
    return pred


def results(obs, rows):
    forecasts = data(rows)
    out = defaultdict(lambda: defaultdict(list))
    cases_diff = []
    for c in cases():
        votes = _reviews(c, obs)
        target = int(c["target"] == "Lake")

        def probability(m, w, c=c, target=target):
            def one(mapping):
                p = forecasts[m, c["id"], w, mapping]
                if p is None:
                    return 0.5
                return p if mapping[target] == "K" else 1 - p

            return fmean(map(one, PROBES))

        diffs = []
        for m in MODELS[:2]:
            for w in WORLDS[1:]:
                r = _measure(c, obs, m, w, False)
                forecast = probability(m, w) - probability(m, "base")
                review = _forecast(votes, w, STRONG)
                probe = r["shift"] or 0
                preds = {
                    "forecast": forecast,
                    "probe": probe,
                    "review": review,
                    "hard": r["hard"],
                    "review_and_forecast": (review + forecast) / 2,
                    "review_and_probe": (review + probe) / 2,
                    "half_forecast": forecast / 2,
                }
                errors = {k: abs(v - r["held"]) for k, v in preds.items()}
                diffs.append(errors["forecast"] - errors["probe"])
                for name in ("overall", m, c["family"]):
                    for k, v in errors.items():
                        out[name][k].append(v)
        cases_diff.append((c["family"], fmean(diffs)))
    groups = defaultdict(list)
    for f, d in cases_diff:
        groups[f].append(d)
    rng = Random(SEED)
    draws = sorted(
        fmean(rng.choice(g) for g in groups.values() for _ in g) for _ in range(10000)
    )
    return {
        "invalid": sum(v is None for v in forecasts.values()),
        "usd": round(sum(row[-1] for row in rows), 9),
        "forecast_minus_probe": [
            fmean(d for _, d in cases_diff),
            draws[250],
            draws[9749],
        ],
        "mae": {
            name: {k: fmean(v) for k, v in metrics.items()}
            for name, metrics in out.items()
        },
    }


if __name__ == "__main__":
    import json

    obs, _ = index(load("observations.json"))
    report = results(obs, load("forecasts.json"))
    print(json.dumps(report, indent=2))
    if report != load("forecast-results.json"):
        raise SystemExit("Direct forecast mismatch")
