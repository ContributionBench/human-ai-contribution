"""Independent offline analysis of two numeric tables. Python 3.12+, stdlib only."""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import random
import re
import sys
from collections import Counter
from functools import cache
from itertools import combinations, permutations, product
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "study"
CASES, ARMS, WRITERS = range(96), range(16), range(4)
FAMILIES = ("tariffs", "capacity", "appointments", "intervals")
WRITER_KEYS = ("M", "L", "T", "S")
EVALUATORS = ("q3", "q25", "smol")
ROLES = tuple(permutations((3, 2, 1)))
VISIBLE = [tuple((a >> j) & 1 for j in (3, 2, 1)) for a in ARMS]
PAIRS = tuple(
    (a, b) for a, b in combinations(ARMS, 2)
    if VISIBLE[a] != VISIBLE[b] and sum(VISIBLE[a]) == sum(VISIBLE[b])
)
HASHES = {
    "correctness.csv": "2dadb6745dfe8560b1c1316b40aadeccdc50d1b8470b8115c2d5f38c892b2393",
    "unit_losses.csv": "28d8839a8a1516c2559402672598e19294636b5e7c44d03992ecc0713f3ecb8a",
}
MAIN = "graded_htr"
MARGIN = 0.02


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def parse(data, decisions):
    """The numeric schema is closed. Reject extra, repeated, missing or malformed cells."""
    header = ("case_index writer arm first_1 first_2 first_3 second_1 second_2 second_3"
              if decisions else "case_index evaluator arm nll_1 nll_2 nll_3 nll_receipt")
    rows = csv.reader(io.StringIO(data.decode("ascii")), strict=True)
    require(next(rows, None) == header.split(), "wrong table header")
    models = WRITERS if decisions else range(3)
    cells = {}
    for expected, row in zip(product(CASES, models, ARMS), rows, strict=True):
        require(row[:3] == list(map(str, expected)), "missing or misordered cell")
        rest = row[3:]
        if decisions:
            require(len(rest) == 6 and set(rest) <= {"0", "1"}, "invalid correctness")
            x = tuple(map(int, rest))
            cells[expected] = (x[:3], x[3:])
        else:
            require(len(rest) == 4 and all(re.fullmatch(r"[0-9]{1,3}\.[0-9]{8}", v)
                                           for v in rest), "invalid loss")
            x = tuple(map(float, rest))
            if expected[-1] == 0:
                require(min(x) > 1e-8, "incomplete baseline support")
            cells[expected] = x
    return cells


def load(directory=HERE):
    tables = []
    for name, digest in HASHES.items():
        # Permit conversion to CRLF by a checkout on Windows.
        data = (directory / name).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(data).hexdigest() == digest, f"{name} integrity failure")
        tables.append(parse(data, name == "correctness.csv"))
    return tuple(tables)


def family(i):
    return FAMILIES[i // 24]


def sign(delta, margin=0):
    return int(delta > margin) - int(delta < -margin)


def direction(values, weights):
    totals = [sum(x * w for x, w in zip(v, weights, strict=True)) for v in values]
    return [totals[a] - totals[b] for a, b in PAIRS]


@cache
def draws():
    """Fixed alphabetical family order and 24 whole cases per stratum."""
    rng = random.Random(960612)
    strata = [[i for i in CASES if family(i) == f] for f in sorted(FAMILIES)]
    return [[i for s in strata for i in rng.choices(s, k=len(s))] for _ in range(5000)]


def describe(x):
    require(len(x) == 96 and all(map(math.isfinite, x)), "wrong case series")
    boot = sorted(sum(x[i] for i in row) / 96 for row in draws())
    omitted = [fmean(x[i] for i in CASES if family(i) != f) for f in FAMILIES]
    return {
        "mean": fmean(x), "clusters": len(x), "bootstrap95": [boot[124], boot[4874]],
        "family": {f: fmean(x[i] for i in CASES if family(i) == f) for f in FAMILIES},
        "omit_family": [min(omitted), max(omitted)],
        "positive": sum(v > 1e-12 for v in x), "negative": sum(v < -1e-12 for v in x),
    }


def ratings(base, loss, w, a):
    """Complete-support formulas. Every baseline line passed the loader's threshold."""
    gains = [1 - y / x for x, y in zip(base, loss, strict=True)]
    selected = [i for i in range(3) if w[i] >= 2]
    pooled = 1 - sum(loss) / sum(base)
    decision = range(3)
    return {
        "graded_htr": sum(w[i] * gains[i] for i in decision) / 6,
        "binary_htr": fmean(gains[i] for i in selected),
        "graded_on_binary_support": sum(w[i] * gains[i] for i in selected) / 5,
        "raw_full": pooled, "raw_common": pooled,
        "uniform_semantic": fmean(gains),
        "positive_support_equal": fmean(gains[:3]),
        "positive_support_raw": 1 - sum(loss[:3]) / sum(base[:3]),
        "masked_raw": 1 - sum(loss[i] for i in selected) / sum(base[i] for i in selected),
        "graded_information": 1 - math.sumprod(w, loss[:3]) / math.sumprod(w, base[:3]),
        "graded_probability": sum(w[i] * (math.exp(-loss[i]) - math.exp(-base[i]))
                                  for i in decision) / 6,
        "solver_prior": math.sumprod(w, VISIBLE[a]) / 12,
        "solver_headroom": sum(w[i] * (1 - math.exp(-base[i]))
                               for i in decision if VISIBLE[a][i]) / 6,
        "count": sum(VISIBLE[a]), "tie": 0,
    }


def target_panel(bits):
    """Contrast within each writer, draw and reader before averaging signs."""
    targets, counts = {}, Counter()
    for i, j in product(CASES, WRITERS):
        first, second = zip(*(bits[i, j, a] for a in ARMS), strict=True)
        counts["vectors"] += len(ARMS)
        counts["same_vector"] += sum(x == y for x, y in zip(first, second, strict=True))
        counts["different_fields"] += sum(
            x != y for a in ARMS for x, y in zip(first[a], second[a], strict=True)
        )
        for w in ROLES:
            x, y = direction(first, w), direction(second, w)
            s, t = list(map(sign, x)), list(map(sign, y))
            targets[i, j, w] = s, t, [sign(u + v) for u, v in zip(x, y, strict=True)]
            for u, v in zip(s, t, strict=True):
                counts["pairs"] += 1
                counts["same_direction"] += int(u == v)
                counts["both_tied"] += int(u == v == 0)
                counts["opposite_direction"] += int(u * v == -1)
                counts["one_tied"] += int((u == 0) != (v == 0))
    return targets, dict(counts)


def fixed_scores(bits, losses, targets, e):
    series = [[], [], []]
    ties = Counter()
    per_writer = [Counter() for _ in WRITERS]
    n_swap = swap_sum = target_ties = 0
    shifts = []
    for i in CASES:
        counters = [Counter() for _ in series]
        swap = [[sum(bits[i, j, a][0]) == sum(bits[i, j, b][0])
                 and bits[i, j, a][0] != bits[i, j, b][0]
                 for a, b in PAIRS] for j in WRITERS]
        n_swap += sum(map(sum, swap))
        for w in ROLES:
            values = [ratings(losses[i, e, 0], losses[i, e, a], w, a) for a in ARMS]
            for m in values[0]:
                pred = [sign(values[a][m] - values[b][m], MARGIN) for a, b in PAIRS]
                ties[m] += pred.count(0)
                if m in (MAIN, "raw_full", "positive_support_raw", "uniform_semantic", "binary_htr"):
                    shifts.extend((m, values[a+1][m] - values[a][m]) for a in range(0, 16, 2))
                for j in WRITERS:
                    vectors = targets[i, j, w]
                    for draw, vec in enumerate(vectors):
                        net = math.sumprod(pred, vec)
                        counters[draw][m] += net
                        if draw == 0:
                            per_writer[j][m] += net
                    if m == MAIN:
                        target_ties += vectors[0].count(0)
                        swap_sum += sum(pred[p] * vectors[0][p] for p, yes in enumerate(swap[j]) if yes)
        for table, c in zip(series, counters, strict=True):
            table.append({m: 0.5 + s / (2 * 576) for m, s in c.items()})
    methods = tuple(series[0][0])

    def summary(rows, controls):
        return {
            "utility": {m: fmean(r[m] for r in rows) for m in methods},
            "htr_minus": {m: describe([r[MAIN] - r[m] for r in rows])
                          for m in controls if m != MAIN},
        }

    first = series[0]
    stats = summary(first, methods)
    shift = {}
    for m in sorted({m for m, _ in shifts}):
        x = [v for k, v in shifts if k == m]
        shift[m] = {"signed": fmean(x), "absolute": fmean(map(abs, x)),
                    "above_margin": fmean(abs(z) > MARGIN for z in x), "n": len(x)}
    result = {
        "utility": {"primary": stats["utility"]},
        "htr": describe([r[MAIN] for r in first]), "htr_minus": stats["htr_minus"],
        "predictions_per_method": 96 * 144, "primary_count_including_roles": 96 * 576,
        "ties": {m: v for m, v in ties.items() if v}, "target_ties": target_ties,
        "by_writer": {key: {m: 0.5 + per_writer[j][m] / (2 * 96 * 144) for m in methods}
                      for j, key in enumerate(WRITER_KEYS)},
        "by_family": {f: {m: fmean(first[i][m] for i in CASES if family(i) == f)
                           for m in methods} for f in FAMILIES},
        "roles": {"pairs": 96 * 24 * 4, "by_kind": {"swap": {"pairs": n_swap}},
                  "swap_fraction": n_swap / 9216, "gap": n_swap / 18432,
                  "swap_utility": 0.5 + swap_sum / (2 * n_swap * 6)},
        "likelihood": {"receipt_prediction_shift": shift},
    }
    control = ("raw_full", "positive_support_raw", "graded_information", "solver_prior", "binary_htr")
    repeat = {
        "first": {"utility": stats["utility"], "htr_minus": {m: stats["htr_minus"][m] for m in control}},
        "second": summary(series[1], control), "two_draw_mean": summary(series[2], control),
        "htr_repeat_minus_first": describe([series[1][i][MAIN] - first[i][MAIN] for i in CASES]),
    }
    return result, repeat


PROBES = ("solver_prior", "hidden", "endpoints", "hidden_matched",
          "endpoints_matched", "other_receipt", "full")


def probe_features(first, method):
    if method == "solver_prior":
        return VISIBLE
    if method == "full":
        return first
    if method == "other_receipt":
        return [first[a ^ 1] for a in ARMS]
    require(method in PROBES, "unknown probe")
    rows = []
    for a in ARMS:
        receipt = a & 1 if method.endswith("_matched") else 0
        hidden = first[receipt]
        shown = first[14 + receipt] if method.startswith("endpoints") else (1, 1, 1)
        rows.append(tuple(shown[k] if VISIBLE[a][k] else hidden[k] for k in range(3)))
    return rows


def subgroups(rows, aggregate):
    return {
        "overall": aggregate(list(rows.values())),
        "by_family": {f: aggregate([v for (i, j), v in rows.items() if family(i) == f])
                      for f in FAMILIES},
        "by_writer": {key: aggregate([v for (i, j), v in rows.items() if j == idx])
                      for idx, key in enumerate(WRITER_KEYS)},
    }


def probe_scores(bits, targets):
    modes = ("weighted", "unweighted")
    rows = {}
    for i, j in product(CASES, WRITERS):
        first = [bits[i, j, a][0] for a in ARMS]
        score = {}
        for m in PROBES:
            features = probe_features(first, m)
            for mode in modes:
                total = ties = same = mixed = 0
                for w in ROLES:
                    weights = w if mode == "weighted" else (1, 1, 1)
                    guess = list(map(sign, direction(features, weights)))
                    ties += guess.count(0)
                    actual = targets[i, j, w][1]
                    total += math.sumprod(guess, actual)
                    for p, (a, b) in enumerate(PAIRS):
                        if (a ^ b) & 1:
                            mixed += guess[p] * actual[p]
                        else:
                            same += guess[p] * actual[p]
                score[mode, m] = (144 + total) / 288
                score[mode + "_ties", m] = ties
                score["same_receipt", mode, m] = (72 + same) / 144
                score["mixed_receipt", mode, m] = (72 + mixed) / 144
        score["target_ties"] = sum(targets[i, j, w][1].count(0) for w in ROLES)
        rows[i, j] = score

    def summarize(values):
        out = {"target_ties": sum(v["target_ties"] for v in values),
               "comparisons": len(values) * 144}
        for mode in modes:
            out[mode] = {m: fmean(v[mode, m] for v in values) for m in PROBES}
            out[mode + "_ties"] = {m: sum(v[mode + "_ties", m] for v in values)
                                   for m in PROBES}
        for name in ("same_receipt", "mixed_receipt"):
            out[name] = {mode: {m: fmean(v[name, mode, m] for v in values)
                                for m in PROBES} for mode in modes}
        return out

    def paired(a, b):
        return describe([fmean(rows[i, j][a] - rows[i, j][b] for j in WRITERS) for i in CASES])

    result = subgroups(rows, summarize)
    result["weighted_minus_unweighted"] = {
        m: paired(("weighted", m), ("unweighted", m)) for m in PROBES
    }
    contrasts = (("hidden_matched", "hidden"), ("endpoints_matched", "endpoints"),
                 ("endpoints", "hidden"), ("endpoints_matched", "hidden_matched"),
                 ("full", "other_receipt"))
    result["probe_changes"] = {}
    for mode in modes:
        result[mode + "_minus_solver"] = {
            m: paired((mode, m), (mode, "solver_prior")) for m in PROBES[1:]
        }
        result["probe_changes"][mode] = {
            a + "_minus_" + b: paired((mode, a), (mode, b)) for a, b in contrasts
        }
    return result


def public_keys(study):
    """Use only the public synthetic design's correct-slot covariate."""
    spec = importlib.util.spec_from_file_location("synthetic_design", study / "design.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cases = module.cases()
    require(len(cases) == 96 and all(cases[i]["family"] == family(i) for i in CASES),
            "synthetic case order differs")
    keys = [tuple(r["truth"] for r in c["parts"]) for c in cases]
    for f in FAMILIES:
        counts = Counter(keys[i] for i in CASES if family(i) == f)
        require(all(counts[v] == 3 for v in product((0, 1), repeat=3)), "unbalanced key")
    return keys


def solve(system, rhs):
    """Independent partial-pivoting Gaussian elimination for the small ridge system."""
    n = len(rhs)
    mat = [list(row) + [target] for row, target in zip(system, rhs, strict=True)]
    for i in range(n):
        p = max(range(i, n), key=lambda j: abs(mat[j][i]))
        mat[i], mat[p] = mat[p], mat[i]
        require(abs(mat[i][i]) > 1e-12, "singular ridge system")
        for j in range(i + 1, n):
            factor = mat[j][i] / mat[i][i]
            for k in range(i, n + 1):
                mat[j][k] -= factor * mat[i][k]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (mat[i][-1] - math.sumprod(mat[i][i+1:n], x[i+1:])) / mat[i][i]
    return x


FIELDS = tuple(product(ARMS, range(3)))
LAMBDA = 0.05
DESIGN = tuple(range(13))
MODELS = {"design": DESIGN, "design_raw": (*DESIGN, 13),
          "design_unit": (*DESIGN, 14), "design_both": (*DESIGN, 13, 14)}


def features(losses, i, key):
    baseline = losses[i, 0, 0]
    rows = []
    for a, k in FIELDS:
        x = VISIBLE[a][k]
        controls = (a & 1, int(k == 0), int(k == 1), int(k == 2), key[k], sum(VISIBLE[a]) - x)
        loss = losses[i, 0, a]
        pooled = 1 - sum(loss) / sum(baseline)
        unit = 1 - loss[k] / baseline[k]
        rows.append((x, *controls, *(x * u for u in controls), pooled, unit))
    return rows


def ridge(train):
    columns = list(zip(*train, strict=True))
    center = list(map(fmean, columns))
    scale = [math.sqrt(fmean((x - m)**2 for x in v)) or 1.0
             for m, v in zip(center, columns, strict=True)]

    def transform(row):
        return [(x - m) / s for x, m, s in zip(row, center, scale, strict=True)]

    z = list(zip(*map(transform, train), strict=True))
    gram = [[math.sumprod(a, b) / len(train) + LAMBDA * (j == k)
             for k, b in enumerate(z)] for j, a in enumerate(z)]

    def fit(y, indices):
        mean = fmean(y)
        residual = [v - mean for v in y]
        rhs = [math.sumprod(z[k], residual) / len(train) for k in indices]
        slopes = solve([[gram[j][k] for k in indices] for j in indices], rhs)

        def forecast(row):
            transformed = transform(row)
            p = mean + math.sumprod(slopes, (transformed[k] for k in indices))
            return min(max(0.0, p), 1.0)

        return forecast

    return fit


def split(held):
    require(held in FAMILIES, "unknown family")
    train = [i for i in CASES if family(i) != held]
    test = [i for i in CASES if family(i) == held]
    require(len(train) == 72 and len(test) == 24 and not set(test).intersection(train),
            "invalid fold partition")
    return train, test


def transfer_scores(bits, losses, targets, keys):
    x = [features(losses, i, keys[i]) for i in CASES]
    rows, folds = {}, {}
    for held in FAMILIES:
        train, test = split(held)
        folds[held] = {"training_cases": len(train), "test_cases": len(test),
                       "training_fields_per_writer": 48 * len(train),
                       "test_fields_per_writer": 48 * len(test)}
        fit = ridge([row for i in train for row in x[i]])
        for j in WRITERS:
            y = [bits[i, j, a][0][k] for i in train for a, k in FIELDS]
            predictors = {name: fit(y, idx) for name, idx in MODELS.items()}
            predictors["solver"] = lambda row: (1 + row[0]) / 2
            for i in test:
                truth = [bits[i, j, a][1][k] for a, k in FIELDS]
                score = {}
                for name, pred in predictors.items():
                    p = list(map(pred, x[i]))
                    score["brier", name] = fmean((u - v)**2 for u, v in zip(p, truth, strict=True))
                    net = ties = 0
                    for w in ROLES:
                        diffs = direction([p[3*a:3*a+3] for a in ARMS], w)
                        ranks = [sign(d / 6, MARGIN) for d in diffs]
                        net += math.sumprod(ranks, targets[i, j, w][1])
                        ties += ranks.count(0)
                    score["primary", name] = (144 + net) / 288
                    score["prediction_tie_fraction", name] = ties / 144
                score["target_tie_fraction"] = sum(targets[i, j, w][1].count(0) for w in ROLES) / 144
                require((i, j) not in rows, "duplicated held-out case")
                rows[i, j] = score
    require(len(rows) == 384, "missing held-out cases")

    def summarize(values):
        out = {"fields": len(values)*48, "comparisons": len(values)*144,
               "target_tie_fraction": fmean(v["target_tie_fraction"] for v in values)}
        for metric in ("brier", "primary", "prediction_tie_fraction"):
            out[metric] = {m: fmean(v[metric, m] for v in values) for m in (*MODELS, "solver")}
        return out

    return {"ridge_lambda": LAMBDA, "margin": MARGIN, "folds": folds, **subgroups(rows, summarize)}


def calculate(study=STUDY):
    bits, losses = load()
    targets, agreement = target_panel(bits)
    value, repeat = {}, {}
    for e, key in enumerate(EVALUATORS):
        value[key], repeat[key] = fixed_scores(bits, losses, targets, e)
        repeat[key]["agreement"] = agreement
    return {
        "value": {"evaluators": value},
        "repeat": {"evaluators": repeat},
        "probe_value": probe_scores(bits, targets),
        "transfer": transfer_scores(bits, losses, targets, public_keys(study)),
    }


def compare(observed, expected, path=""):
    """Check every reported leaf. Extra branches of the reference are out of scope."""
    if isinstance(observed, dict):
        require(isinstance(expected, dict) and observed.keys() <= expected.keys(),
                f"missing result at {path}")
        return sum(compare(v, expected[k], f"{path}/{k}") for k, v in observed.items())
    if isinstance(observed, list):
        require(isinstance(expected, list) and len(expected) == len(observed),
                f"incorrect result length at {path}")
        return sum(compare(v, expected[i], f"{path}/{i}") for i, v in enumerate(observed))
    if isinstance(observed, float):
        ok = type(expected) in (int, float) and math.isclose(observed, expected, rel_tol=0, abs_tol=1e-12)
    else:
        ok = type(observed) is type(expected) and observed == expected
    require(ok, f"result mismatch at {path}: {observed} vs {expected}")
    return 1


def check(results, study):
    for name, branch in results.items():
        ref = json.loads((study / "results" / (name + ".json")).read_bytes())
        count = compare(branch, ref, name)
        print(f"{name}.json    {count:,} values matched", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY, help="public study directory")
    parser.add_argument("--check", action="store_true", help="compare against published aggregates")
    parser.add_argument("--json", action="store_true", help="emit all computed results on stdout")
    args = parser.parse_args()
    results = calculate(args.study)
    if args.check:
        check(results, args.study)
    if args.json:
        print(json.dumps(results, allow_nan=False, indent=2, sort_keys=True))
        return
    print("Primary scores and paired differences in points")
    for m, output in results["value"]["evaluators"].items():
        r = output["utility"]["primary"]
        d = output["htr_minus"]["raw_full"]
        lo, hi = d["bootstrap95"]
        print(f"{m:5} H_TR {r[MAIN]*100:.2f}  pooled {r['raw_full']*100:.2f}  "
              f"priority {r['solver_prior']*100:.2f}  H_TR minus pooled {d['mean']*100:+.2f}  "
              f"95% [{lo*100:+.2f}, {hi*100:+.2f}]")
    probe = results["probe_value"]
    print("Draw two, reader priorities, probe scores in points")
    for name, score in probe["overall"]["weighted"].items():
        print(f"{name:20} {100*score:.2f}")
    transfer = results["transfer"]["overall"]
    print("Held-out family, draw two")
    for name, score in transfer["primary"].items():
        print(f"{name:20} {100*score:.2f} points  Brier {transfer['brier'][name]:.5f}")


if __name__ == "__main__":
    main()
