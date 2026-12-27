"""Leave one task family out. Learn the same forecast from different evidence."""

import json
from statistics import fmean

from .design import FAMILIES, MODELS, PROBES, WORLDS, cases
from .replay import GUIDES, _measure, _reviews, _status, index, load

METHODS = ("review", "hard", "probabilities", "relative", "both")


def features(obs, c, writer, w, votes):
    target = int(c["target"] == "Lake")
    context = [1.0]
    hard = []
    for arm in ("base", w):
        for g in GUIDES:
            status = _status(votes[arm, g])
            context.extend(
                float(status == k) for k in ("supported", "contradicted", "unresolved")
            )
        code_votes = []
        for k in PROBES:
            answer = obs[writer, c["id"], arm, k][0]
            code_votes.append(int(answer == k[target]) if answer in tuple(k) else 0.5)
        hard.append(fmean(code_votes))
    r = _measure(c, obs, writer, w, False)
    b, a = r["reference_nats"], r["prompt_nats"]
    if r["htr"] is None:
        pr = [0.5, 0.5]
        delta = [0.0]
        flag = [0.0]
    else:
        pr = [r["reference_probability"], r["prompt_probability"]]
        delta = [(b - a) / (b + a)]
        flag = [1.0]
    rows = {
        "review": context,
        "hard": context + hard,
        "probabilities": context + flag + pr,
        "relative": context + flag + delta,
        "both": context + flag + pr + delta,
    }
    return rows, r["held"]


def _solve(rows, *, penalty=1):
    """Gauss-Jordan elimination with partial pivoting on the ridge normal equations."""
    n = len(rows)
    a = [row.copy() for row in rows]
    for i in range(n):
        if i:
            a[i][i] += penalty
    for i in range(n):
        pivot = max(range(i, n), key=lambda j: abs(a[j][i]))
        a[i], a[pivot] = a[pivot], a[i]
        base = [v / a[i][i] for v in a[i]]
        for j in range(n):
            if i != j:
                scale = a[j][i]
                a[j] = [v - scale * s for v, s in zip(a[j], base)]
        a[i] = base
    return [row[-1] for row in a]


def crossfit(groups):
    """Build each training system by summing only the other families' products."""
    systems = {}
    for family, data in groups.items():
        cols = list(zip(*(x + [y] for x, y in data)))
        systems[family] = [
            [sum(a * b for a, b in zip(left, right)) for right in cols]
            for left in cols[:-1]
        ]
    errors = {}
    for test, data in groups.items():
        train = [matrix for f, matrix in systems.items() if f != test]
        combined = [[sum(col) for col in zip(*rows)] for rows in zip(*train)]
        coef = _solve(combined)

        def predict(x, coef=coef):
            return max(-1, min(1, sum(w * i for w, i in zip(coef, x, strict=True))))

        errors[test] = fmean(abs(y - predict(x)) for x, y in data)
    return errors


def results(obs):
    tables = {}
    for writer in MODELS[:2]:
        groups = {m: {f: [] for f in FAMILIES} for m in METHODS}
        for c in cases():
            votes = _reviews(c, obs)
            for w in WORLDS[1:]:
                rows, y = features(obs, c, writer, w, votes)
                for method, x in rows.items():
                    groups[method][c["family"]].append((x, y))
        tables[writer] = {m: crossfit(groups[m]) for m in METHODS}

    def average(names, fs):
        return {
            m: round(fmean(tables[k][m][f] for k in names for f in fs), 9)
            for m in METHODS
        }

    return {
        "overall": average(tables, FAMILIES),
        "by_writer": {k: average([k], FAMILIES) for k in tables},
        "by_family": {f: average(tables, [f]) for f in FAMILIES},
    }


if __name__ == "__main__":
    obs, _ = index(load("observations.json"))
    report = results(obs)
    print(json.dumps(report, indent=2))
    if report != load("calibration-results.json"):
        raise SystemExit("Cross-validation mismatch")
