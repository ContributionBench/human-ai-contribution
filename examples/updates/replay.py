"""Recompute support recovery and held-out choice errors from public code traces."""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import fmean

from contributionbench.decision_htr import (
    code_probability,
    decision_htr,
    plan_probe,
    probe_decision,
)
from contributionbench.ideas import _CODES, _decode, _merge
from contributionbench.pair import _passages

from .design import (
    FAMILIES,
    HOLDOUT,
    MODELS,
    PROBES,
    SEED,
    WORLDS,
    cases,
    decision,
    digest,
    schedule,
)

ROOT = Path(__file__).parent
GUIDES = tuple((m, i) for m in MODELS for i in range(2))
LUNA, TERRA, SOL, ASTRA = MODELS
STRONG = ((SOL, 0), (ASTRA, 1))
REVERSE = ((ASTRA, 0), (SOL, 1))
CONTROL = ((TERRA, 0), (TERRA, 1))


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def index(rows, *, plan=None):
    if plan is None:
        plan = schedule()
    if len(rows) != len(plan):
        raise ValueError("Missing or extra API responses.")
    obs = {}
    costs = defaultdict(float)
    counts = Counter()
    for n, sha, code, evidence, inp, out, cost in rows:
        if type(n) is not int or not 0 <= n < len(plan):
            raise ValueError("Invalid schedule index.")
        m, c, w, k, p = plan[n]
        key = m, c, w, k
        if key in obs or sha != digest(p):
            raise ValueError("Duplicate response or prompt mismatch.")
        if (
            not isinstance(code, str)
            or not code
            or (evidence is not None and (k not in PROBES or code not in tuple(k)))
        ):
            raise ValueError("Unexpected response code or token evidence.")
        if evidence is not None:
            code_probability(code, evidence)
            if evidence["KV".index(code)] is None:
                raise ValueError("Missing chosen token.")
        if (
            type(inp) is not int
            or type(out) is not int
            or inp <= 0
            or out < 0
            or type(cost) not in (int, float)
            or not 0 <= cost < math.inf
        ):
            raise ValueError("Invalid usage record.")
        obs[key] = (code, evidence)
        group = k if k.startswith("review") else "probe" if k in PROBES else "holdout"
        costs[f"{m} {group}"] += cost
        counts["requests"] += 1
        counts["input_tokens"] += inp
        counts["output_tokens"] += out
        if not k.startswith("review"):
            counts["invalid_codes"] += int(code not in tuple(k))
        if k in PROBES:
            counts["missing_summary"] += int(evidence is None)
    return obs, {**counts, "usd": {k: round(v, 9) for k, v in sorted(costs.items())}}


def template(case, branch):
    base = case["facts"]["base"]
    return {
        "instruction": decision(base, "KV").splitlines()[0],
        "reference": base,
        "prompt": case["facts"][branch],
        "choices": ["Pine", "Lake"],
        "target": int(case["target"] == "Lake"),
    }


def example(obs):
    case = next(cases())
    sample = template(case, "east")
    trace = {}
    for w in ("base", "east"):
        for code in PROBES:
            prompt = decision(case["facts"][w], code)
            trace[prompt] = obs[TERRA, case["id"], w, code][1]
    assert set(plan_probe(sample)) == set(trace)
    return sample, probe_decision(sample, trace.__getitem__)


def _reviews(case, obs, guides=GUIDES):
    votes = {}
    for w, facts in case["facts"].items():
        n = len(_passages(facts))
        for m, i in guides:
            code = obs[m, case["id"], w, f"review{i}"][0]
            votes[w, (m, i)] = _decode(code, _CODES[i], {1}, n).get(1)
    return votes


def _status(vote):
    return vote["status"] if vote else "unresolved"


def _transition(votes, w, guides, strict=True):
    def status(arm):
        a, b = [votes[arm, g] for g in guides]
        if strict:
            return _merge(a, b)[0]
        return _status(a) if _status(a) == _status(b) else "unresolved"

    before, after = status("base"), status(w)
    if "unresolved" in (before, after):
        return None
    return before == "untraced" and after == "supported"


def _forecast(votes, w, guides):
    def support(arm):
        return fmean(
            {"supported": 1, "contradicted": 0}.get(_status(votes[arm, g]), 0.5)
            for g in guides
        )

    return support(w) - support("base")


def _measure(case, obs, m, w, residual):
    idx = int(case["target"] == "Lake")

    def raw(arm, code):
        return obs[m, case["id"], arm, code]

    def rate(arm, codes):
        def indicator(code):
            answer = raw(arm, code)[0]
            return int(answer == code[idx]) if answer in tuple(code) else 0.5

        return fmean(map(indicator, codes))

    def probabilities(arm):
        return [
            code_probability(code[idx], raw(arm, code)[1], residual=residual)
            for code in PROBES
        ]

    report = decision_htr(probabilities("base"), probabilities(w))
    return {
        "held": rate(w, HOLDOUT) - rate("base", HOLDOUT),
        "hard": rate(w, PROBES) - rate("base", PROBES),
        **report,
    }


def _case(case, obs, residual):
    votes = _reviews(case, obs)
    metrics = {"invalid_reviews": sum(v is None for v in votes.values())}
    metrics["fallback_over_joint_contradiction"] = 0
    selected = defaultdict(set)
    errors = defaultdict(list)
    for w in WORLDS[1:]:
        primary = _transition(votes, w, STRONG)
        forecast = _forecast(votes, w, STRONG)
        decisions = {}
        for m in (LUNA, TERRA):
            r = _measure(case, obs, m, w, residual)
            decisions[m] = r
            shift = r["shift"] or 0
            preds = {
                "hybrid": (forecast + shift) / 2,
                "review": forecast,
                "half_review": forecast / 2,
                "all_reviews": _forecast(votes, w, GUIDES),
                "own_reviews": _forecast(votes, w, ((m, 0), (m, 1))),
                "probe": shift,
                "hard": r["hard"],
                "one_mapping": r["by_mapping"][0] or 0,
                "zero": 0,
            }
            for label, p in preds.items():
                err = abs(p - r["held"])
                errors[label].append(err)
                errors[m + " " + label].append(err)
            for name, boolean in [
                ("available", r["htr"] is not None),
                ("opposite", r["opposite_directions"] is True),
            ]:
                metrics[m + " " + name] = metrics.get(m + " " + name, 0) + int(boolean)
        terra = (decisions[TERRA]["htr"] or 0) > 0
        current = _merge(*(votes[w, g] for g in STRONG))[0]
        if primary is None:
            if terra and current == "contradicted" and w != case["supported"]:
                metrics["fallback_over_joint_contradiction"] += 1
            metrics["deferred"] = metrics.get("deferred", 0) + 1

        def single(g, w=w):
            return (
                _status(votes["base", g]) == "untraced"
                and _status(votes[w, g]) == "supported"
            )

        choices = {
            "review": bool(primary),
            "current_only": current == "supported",  # post-hoc, assumes unknown base
            "hybrid": terra if primary is None else primary,
            "matched_reviews": all(single(g) for g in CONTROL)
            if primary is None
            else primary,
            "strict_terra": bool(_transition(votes, w, CONTROL))
            if primary is None
            else primary,
            "reversed": bool(_transition(votes, w, REVERSE)),
            "status_only": bool(_transition(votes, w, STRONG, False)),
            "probe": terra,
            "hard": decisions[TERRA]["hard"] > 0,
            "hard_fallback": decisions[TERRA]["hard"] > 0
            if primary is None
            else primary,
            **{f"{m} guide {i}": single((m, i)) for m, i in GUIDES},
        }
        for label, chosen in choices.items():
            selected[label].update([w] if chosen else [])
    truth = case["supported"]
    for label, chosen in selected.items():
        metrics[label + " pair"] = int(chosen == {truth})
        metrics[label + " true"] = int(truth in chosen)
        metrics[label + " false"] = int(bool(chosen - {truth}))
    for label in ("hybrid", "matched_reviews", "hard_fallback"):
        d = metrics[label + " pair"] - metrics["review pair"]
        metrics[label + " rescues"] = int(d == 1)
        metrics[label + " harms"] = int(d == -1)
    metrics.setdefault("deferred", 0)
    metrics.update({k + " mae": fmean(v) for k, v in errors.items()})
    return metrics


def paired(groups, draws=10000):
    """A single sample includes both worlds and both writers of each case."""
    rng = Random(SEED)
    names = [
        "support",
        "behavior",
        "support_vs_matched",
        "behavior_vs_half",
        "probe_vs_hard",
        "hybrid_vs_hard",
        "hybrid_vs_probe",
        "hybrid_vs_all",
    ]

    def gains(row):
        return (
            row["hybrid pair"] - row["review pair"],
            row["review mae"] - row["hybrid mae"],
            row["hybrid pair"] - row["matched_reviews pair"],
            row["half_review mae"] - row["hybrid mae"],
            row["hard mae"] - row["probe mae"],
            row["hard mae"] - row["hybrid mae"],
            row["probe mae"] - row["hybrid mae"],
            row["all_reviews mae"] - row["hybrid mae"],
        )

    blocks = [list(map(gains, g)) for g in groups]
    original = [r for block in blocks for r in block]
    estimates = [[] for _ in names]
    for _ in range(draws):
        sample = [rng.choice(block) for block in blocks for __ in block]
        for cols, arr in zip(zip(*sample), estimates):
            arr.append(fmean(cols))
    result = {}
    for name, raw, arr in zip(names, zip(*original), estimates):
        arr.sort()
        result[name] = [
            fmean(raw),
            arr[int(0.025 * draws)],
            arr[int(0.975 * draws) - 1],
        ]
    return result


def _summary(block):
    def value(k):
        values = [x[k] for x in block]
        return fmean(values) if k.endswith(" mae") else sum(values)

    return {"n": len(block), **{k: value(k) for k in sorted(block[0])}}


def results(obs, *, intervals=True):
    groups = {f: [] for f in FAMILIES}
    sensitivity = []
    for case in cases():
        groups[case["family"]].append(_case(case, obs, False))
        sensitivity.append(_case(case, obs, True))
    all_rows = [row for rows in groups.values() for row in rows]
    return {
        "overall": _summary(all_rows),
        "by_family": {f: _summary(g) for f, g in groups.items()},
        "without_series": _summary(
            [x for f, g in groups.items() if f != "series" for x in g]
        ),
        "residual_bound": _summary(sensitivity),
        **({"paired": paired(list(groups.values()))} if intervals else {}),
    }


if __name__ == "__main__":
    obs, usage = index(load("observations.json"))
    report = {"usage": usage, **results(obs)}
    print(json.dumps({k: report[k] for k in ("overall", "paired", "usage")}, indent=2))
    if report != load("results.json"):
        raise SystemExit("Replay mismatch")
