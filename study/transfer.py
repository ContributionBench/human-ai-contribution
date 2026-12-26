"""Exploratory transfer from first-draw families to a disjoint family on draw two."""

import math
from dataclasses import dataclass
from statistics import fmean

import design
import metrics
import observations as obs
import reference
import repeat
import value

LAMBDA = 0.05
MARGIN = 0.02
FIELDS = tuple((a, i) for a in value.ARMS for i in range(3))
OTHERS = ("receipt", "first", "second", "third", "correct_B", "visible_siblings")
CONTROLS = ("visible", *OTHERS, *("visible_x_" + x for x in OTHERS))
RAW = len(CONTROLS)
UNIT = RAW + 1
BASE = tuple(range(RAW))
COLUMNS = {
    "design": BASE,
    "design_raw": (*BASE, RAW),
    "design_unit": (*BASE, UNIT),
    "design_both": (*BASE, RAW, UNIT),
}
METHODS = ("solver", *COLUMNS)
CONTRASTS = (
    ("design", "solver"),
    ("design_raw", "design"),
    ("design_unit", "design"),
    ("design_both", "design"),
    ("design_both", "design_raw"),
    ("design_both", "design_unit"),
    ("design_unit", "design_raw"),
)


def _solve(gram, cross):
    """Cholesky solve of a positive-definite penalized Gram system."""
    n = len(cross)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            t = gram[i][j] - math.fsum(lower[i][k] * lower[j][k] for k in range(j))
            lower[i][j] = math.sqrt(t) if i == j else t / lower[j][j]
    rhs = list(cross)
    for i in range(n):
        rhs[i] = (rhs[i] - math.fsum(lower[i][j] * rhs[j] for j in range(i))) / lower[
            i
        ][i]
    for i in reversed(range(n)):
        rhs[i] = (
            rhs[i] - math.fsum(lower[j][i] * rhs[j] for j in range(i + 1, n))
        ) / lower[i][i]
    return tuple(rhs)


@dataclass(frozen=True)
class Model:
    intercept: float
    slopes: tuple
    indices: tuple
    means: tuple
    scales: tuple

    def predict(self, row):
        obs.valid(len(row) == len(self.means), "prediction width")
        y = self.intercept + math.fsum(
            b * (row[j] - self.means[j]) / self.scales[j]
            for b, j in zip(self.slopes, self.indices, strict=True)
            if self.scales[j]
        )
        obs.valid(math.isfinite(y), "nonfinite prediction")
        return max(0.0, min(1.0, y))


class Ridge:
    """Compute the shared feature moments on the training partition only."""

    def __init__(self, rows):
        columns = tuple(zip(*rows, strict=True))
        obs.valid(
            columns and all(math.isfinite(v) for col in columns for v in col),
            "training features",
        )
        self.n = len(columns[0])
        self.means = tuple(fmean(col) for col in columns)
        self.scales = tuple(
            0.0 if min(c) == max(c) else math.sqrt(fmean((v - m) ** 2 for v in c))
            for c, m in zip(columns, self.means, strict=True)
        )
        self.z = tuple(
            tuple((v - m) / s if s else 0.0 for v in c)
            for c, m, s in zip(columns, self.means, self.scales, strict=True)
        )
        self.gram = tuple(
            tuple(
                math.sumprod(x, y) / self.n + (LAMBDA if i == j else 0)
                for j, y in enumerate(self.z)
            )
            for i, x in enumerate(self.z)
        )

    def fit(self, y, indices):
        obs.valid(
            len(y) == self.n and all(v in (0, 1) for v in y), "binary training labels"
        )
        obs.valid(
            indices
            and len(set(indices)) == len(indices)
            and all(0 <= i < len(self.z) for i in indices),
            "column selection",
        )
        intercept = fmean(y)
        residual = tuple(v - intercept for v in y)
        cross = [math.sumprod(self.z[i], residual) / self.n for i in indices]
        g = [[self.gram[i][j] for j in indices] for i in indices]
        return Model(
            intercept, _solve(g, cross), tuple(indices), self.means, self.scales
        )


def features(c, row):
    obs.valid(c["id"] == row["id"], "case order")
    key = tuple(p["truth"] for p in c["parts"])
    obs.valid(len(key) == 3 and all(t in (0, 1) for t in key), "truth")
    losses = row["unit_losses"]
    obs.valid(set(losses) == set(value.ARMS), "arm coverage")
    base = losses[value.REF]
    obs.valid(
        len(base) == 4 and all(b > metrics.EPSILON for b in base[:3]), "unit support"
    )
    out = {}
    for arm in value.ARMS:
        current = losses[arm]
        raw = metrics.predict(base, current, (3, 2, 1), arm[:3])["raw_full"]
        obs.valid(raw is not None, "raw support")
        for i in range(3):
            v = int(arm[i])
            rest = (
                int(arm[3]),
                int(i == 0),
                int(i == 1),
                int(i == 2),
                key[i],
                arm[:3].count("1") - v,
            )
            gain = 1 - current[i] / base[i]
            obs.valid(math.isfinite(gain), "unit gain")
            out[arm, i] = (v, *rest, *(v * x for x in rest), raw, gain)
    return out


def _forecast(x, model=None):
    def probability(a, i):
        return model.predict(x[a, i]) if model is not None else 0.5 + 0.5 * int(a[i])

    return {a: tuple(probability(a, i) for i in range(3)) for a in value.ARMS}


def score_case(guesses, truth):
    """Average all field losses and primary pair credits for one case and writer."""
    brier = fmean((guesses[a][i] - truth[a][i]) ** 2 for a, i in FIELDS)
    product = ties = actual = n = 0
    for w in value.ORIENTATIONS:
        ratings = {a: value.weighted(guesses[a], w) / 6 for a in value.ARMS}
        points = {a: value.weighted(truth[a], w) for a in value.ARMS}
        for a, b in value.PRIMARY:
            p = value.direction(ratings[a], ratings[b], MARGIN)
            t = value.sign(points[a] - points[b])
            product += p * t
            ties += int(p == 0)
            actual += int(t == 0)
            n += 1
    obs.valid(n == 144, "reader comparisons")
    return {
        "brier": brier,
        "primary": 0.5 + 0.5 * product / n,
        "prediction_tie_fraction": ties / n,
        "target_tie_fraction": actual / n,
    }


def _summary(rows):
    n = len(rows)
    out = {
        "cases": len({cid for cid, _ in rows}),
        "writers": len({w for _, w in rows}),
        "fields": n * len(FIELDS),
        "comparisons": n * 144,
    }
    for metric in ("brier", "primary", "prediction_tie_fraction"):
        out[metric] = {m: fmean(r[m][metric] for r in rows.values()) for m in METHODS}
    out["target_tie_fraction"] = fmean(
        r["solver"]["target_tie_fraction"] for r in rows.values()
    )
    out["gains"] = {
        a + "_over_" + b: {
            "brier_reduction": out["brier"][b] - out["brier"][a],
            "primary_increase": out["primary"][a] - out["primary"][b],
        }
        for a, b in CONTRASTS
    }
    return out


def compare(cases, records, first, second):
    family = {c["id"]: c["family"] for c in cases}
    obs.valid(
        len(family) == len(cases) and set(family.values()) == set(design.FAMILIES),
        "families",
    )
    for panel in (first, second):
        obs.valid(set(panel) == set(family), "case coverage")
        for item in panel.values():
            obs.valid(set(item) == set(value.WRITERS), "writer coverage")
            for answers in item.values():
                obs.valid(
                    set(answers) == set(value.ARMS)
                    and all(
                        len(bits) == 3
                        and all(type(x) is int and x in (0, 1) for x in bits)
                        for bits in answers.values()
                    ),
                    "correctness vectors",
                )
    x = {c["id"]: features(c, row) for c, row in zip(cases, records, strict=True)}
    rows = {}
    folds = {}
    for held in design.FAMILIES:
        train = [k for k, f in family.items() if f != held]
        test = [k for k, f in family.items() if f == held]
        ridge = Ridge([x[k][a, i] for k in train for a, i in FIELDS])
        folds[held] = {
            "training_cases": len(train),
            "training_fields_per_writer": ridge.n,
            "test_cases": len(test),
            "test_fields_per_writer": len(test) * len(FIELDS),
        }
        for writer in value.WRITERS:
            y = [first[k][writer][a][i] for k in train for a, i in FIELDS]
            fitted = {m: ridge.fit(y, cols) for m, cols in COLUMNS.items()}
            for k in test:
                obs.valid((k, writer) not in rows, "duplicate test case")
                rows[k, writer] = {
                    m: score_case(_forecast(x[k], fitted.get(m)), second[k][writer])
                    for m in METHODS
                }
    obs.valid(len(rows) == len(cases) * len(value.WRITERS), "out-of-family coverage")
    return {
        "ridge_lambda": LAMBDA,
        "margin": MARGIN,
        "folds": folds,
        "overall": _summary(rows),
        "by_family": {
            f: _summary({k: v for k, v in rows.items() if family[k[0]] == f})
            for f in design.FAMILIES
        },
        "by_writer": {
            w: _summary({k: v for k, v in rows.items() if k[1] == w})
            for w in value.WRITERS
        },
    }


def replay():
    cases = design.cases()
    first, _ = value.make_observed(obs.panel_data("value", design.requests()), cases)
    second, _ = value.make_observed(repeat.load_second(), cases)
    records = reference.load(cases)["q3"][0]
    return compare(cases, records, first, second)


if __name__ == "__main__":
    obs.dump(replay())
