"""Post-hoc same-writer probes. Predict from draw one and score on draw two."""

from collections import Counter
from statistics import fmean

import design
import observations as obs
import repeat
import value

ARMS = tuple(sorted({a for pair in value.PRIMARY for a in pair}))
PROBES = {
    "solver_prior": (),
    "hidden": ("0000",),
    "endpoints": ("0000", "1110"),
    "hidden_matched": ("0000", "0001"),
    "endpoints_matched": ("0000", "0001", "1110", "1111"),
    "other_receipt": ARMS,
    "full": ARMS,
}
METHODS = tuple(PROBES)
MODES = ("weighted", "unweighted")
EQUAL = (1, 1, 1)
CONTRASTS = (
    ("hidden_matched", "hidden"),
    ("endpoints_matched", "endpoints"),
    ("endpoints", "hidden"),
    ("endpoints_matched", "hidden_matched"),
    ("full", "other_receipt"),
)


def _bits(x):
    obs.valid(
        len(x) == 3 and all(type(v) is int and v in (0, 1) for v in x), "correctness"
    )
    return tuple(x)


def predict(method, first):
    """Read exactly the designated first-draw cells and return integer rank features."""
    obs.valid(method in PROBES, "unknown probe")
    paid = {k: _bits(first[k]) for k in PROBES[method]}
    result = {}
    for a in ARMS:
        if method == "solver_prior":
            # Twice the solver's field probability minus one. Rank invariant.
            x = tuple(map(int, a[:3]))
        elif method == "full":
            x = paid[a]
        elif method == "other_receipt":
            x = paid[a[:3] + str(1 - int(a[3]))]
        else:
            d = a[3] if method.endswith("_matched") else "0"
            hidden = paid["000" + d]
            shown = paid["111" + d] if method.startswith("endpoints") else (1, 1, 1)
            x = tuple(shown[i] if a[i] == "1" else hidden[i] for i in range(3))
        result[a] = x
    return result


def score_case(first, second):
    """One writer and one case. Role weights always apply to the evaluation target."""
    probes = {m: predict(m, first) for m in METHODS}
    target = {a: _bits(second[a]) for a in ARMS}
    scores = {mode: Counter() for mode in MODES}
    ties = {mode: Counter() for mode in MODES}
    by_receipt = {
        k: {mode: Counter() for mode in MODES}
        for k in ("same_receipt", "mixed_receipt")
    }
    counts = Counter()
    for w in value.ORIENTATIONS:
        for a, b in value.PRIMARY:
            group = "same_receipt" if a[3] == b[3] else "mixed_receipt"
            counts[group] += 1
            actual = value.sign(
                value.weighted(target[a], w) - value.weighted(target[b], w)
            )
            counts["target_ties"] += int(actual == 0)
            for m, p in probes.items():
                for mode, weights in (("weighted", w), ("unweighted", EQUAL)):
                    sign = value.sign(
                        value.weighted(p[a], weights) - value.weighted(p[b], weights)
                    )
                    ties[mode][m] += int(sign == 0)
                    scores[mode][m] += sign * actual
                    by_receipt[group][mode][m] += sign * actual
    obs.valid(
        counts["same_receipt"] == counts["mixed_receipt"] == 72, "primary accounting"
    )
    out = {"target_ties": counts["target_ties"]}
    for mode in MODES:
        out[mode] = {m: (144 + s) / 288 for m, s in scores[mode].items()}
        out[mode + "_ties"] = dict(ties[mode])
    for key, data in by_receipt.items():
        out[key] = {
            mode: {m: (72 + s) / 144 for m, s in d.items()} for mode, d in data.items()
        }
    return out


def _summary(rows):
    out = {
        "cases": len({k for k, _ in rows}),
        "writers": len({w for _, w in rows}),
        "comparisons": 144 * len(rows),
        "target_ties": sum(r["target_ties"] for r in rows.values()),
    }
    for mode in MODES:
        out[mode] = {m: fmean(r[mode][m] for r in rows.values()) for m in METHODS}
        out[mode + "_ties"] = {
            m: sum(r[mode + "_ties"][m] for r in rows.values()) for m in METHODS
        }
    for group in ("same_receipt", "mixed_receipt"):
        out[group] = {
            mode: {m: fmean(r[group][mode][m] for r in rows.values()) for m in METHODS}
            for mode in MODES
        }
    return out


def compare(cases, first, second):
    family = {c["id"]: c["family"] for c in cases}
    obs.valid(
        len(family) == len(cases)
        and set(family.values()) == set(design.FAMILIES)
        and all(k.split("-")[0] == f for k, f in family.items()),
        "family alignment",
    )
    for panel in (first, second):
        obs.valid(set(panel) == set(family), "case alignment")
        for writers in panel.values():
            obs.valid(set(writers) == set(value.WRITERS), "writer alignment")
            obs.valid(
                all(set(x) == set(value.ARMS) for x in writers.values()),
                "arm alignment",
            )
    rows = {
        (k, w): score_case(first[k][w], second[k][w])
        for k in family
        for w in value.WRITERS
    }

    def paired(mode, m, other, n):
        return obs.describe(
            {
                k: fmean(
                    rows[k, w][mode][m] - rows[k, w][other][n] for w in value.WRITERS
                )
                for k in family
            }
        )

    out = {
        "calls_per_case_writer": {k: len(v) for k, v in PROBES.items()},
        "arms_per_method": {k: list(v) for k, v in PROBES.items()},
        "overall": _summary(rows),
        "by_family": {
            f: _summary({k: v for k, v in rows.items() if family[k[0]] == f})
            for f in design.FAMILIES
        },
        "by_writer": {
            w: _summary({k: v for k, v in rows.items() if k[1] == w})
            for w in value.WRITERS
        },
        "weighted_minus_unweighted": {
            m: paired("weighted", m, "unweighted", m) for m in METHODS
        },
    }
    out["probe_changes"] = {}
    for mode in MODES:
        out[mode + "_minus_solver"] = {
            m: paired(mode, m, mode, "solver_prior")
            for m in METHODS
            if m != "solver_prior"
        }
        out["probe_changes"][mode] = {
            a + "_minus_" + b: paired(mode, a, mode, b) for a, b in CONTRASTS
        }
    return out


def replay():
    cases = design.cases()
    first, _ = value.make_observed(obs.panel_data("value", design.requests()), cases)
    second, _ = value.make_observed(repeat.load_second(), cases)
    return compare(cases, first, second)


if __name__ == "__main__":
    obs.dump(replay())
