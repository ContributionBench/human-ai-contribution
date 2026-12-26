"""Exploratory, offline comparison of action probabilities and fixed-answer scores."""

import gzip
import json
import math
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import design
import fork_units as fu
import metrics
import observations as obs
import unit_archive as ua
import value

FIXED = (
    "graded_htr",
    "raw_full",
    "graded_information",
    "binary_htr",
    "positive_support_equal",
    "positive_support_raw",
    "graded_probability",
    "solver_prior",
    "solver_headroom",
)
PROBS = ("choice_token", "truth_prefix", "marginal")
METHODS = (*FIXED, *PROBS, "fork_greedy", *(k + "_htr" for k in PROBS))
TARGETS = ("hosted", "local", "expected", "draws")
MARGIN = 0.02


def tree(logp, truth):
    """Build the grammar's full joint law, in correctness coordinates."""
    ref = fu.probabilities(logp, truth)
    q = {k: fu.normalize(logp[k]) for k in fu.PRIORS}
    joint = {}
    for s in fu.TRIPLES:
        correct = tuple(int(a == b) for a, b in zip(s, truth, strict=True))
        joint[correct] = math.prod(q[s[:i]]["AB".index(t)] for i, t in enumerate(s))
    obs.valid(
        len(joint) == 8
        and math.isclose(math.fsum(joint.values()), 1, abs_tol=2e-15, rel_tol=0),
        "joint mass",
    )
    marginal = tuple(
        math.fsum(p for bits, p in joint.items() if bits[i]) for i in range(3)
    )
    for t, m, a in zip(truth, marginal, ref["marginal_A"], strict=True):
        obs.valid(
            math.isclose(m, a if t == "A" else 1 - a, abs_tol=2e-15, rel_tol=0),
            "marginal",
        )
    tokens = []
    prefix = []
    chosen = ""
    for i, t in enumerate(truth):
        j = "AB".index(t)
        tokens.append(math.exp(logp[truth[:i]][j]))
        prefix.append(q[truth[:i]][j])
        a, b = q[chosen]
        chosen += "A" if a >= b else "B"
    return {
        "joint": joint,
        "choice_token": tuple(tokens),
        "truth_prefix": tuple(prefix),
        "marginal": marginal,
        "fork_greedy": tuple(int(a == b) for a, b in zip(chosen, truth, strict=True)),
        "choices": tuple("AB".index(t) for t in chosen),
        "allowed": tuple(math.fsum(map(math.exp, logp[k])) for k in fu.PRIORS),
    }


def reward_distribution(joint, w):
    """Map the eight correctness outcomes to raw reader points 0 through 6."""
    bins = [[] for _ in range(7)]
    for bits, p in joint.items():
        bins[value.weighted(bits, w)].append(p)
    return tuple(map(math.fsum, bins))


def draw_target(left, right):
    """P(left wins) - P(right wins), P(tie), assuming independent draws."""
    wins = math.fsum(p * math.fsum(right[:i]) for i, p in enumerate(left))
    losses = math.fsum(p * math.fsum(left[:i]) for i, p in enumerate(right))
    ties = math.fsum(p * q for p, q in zip(left, right, strict=True))
    obs.valid(
        math.isclose(wins + losses + ties, 1, abs_tol=5e-15, rel_tol=0), "draw mass"
    )
    return wins - losses, ties


def _nll(vector):
    # The trailing unit only satisfies the common four-unit score interface.
    # Its zero grade removes it entirely from graded_htr.
    return tuple(-math.log(min(1, p)) if p else math.inf for p in vector) + (1.0,)


def predictions(row, trees, w):
    out = {}
    base = row["unit_losses"][value.REF]
    for arm, t in trees.items():
        fixed = metrics.predict(base, row["unit_losses"][arm], w, arm[:3])
        d = {m: fixed[m] for m in FIXED}
        for m in (*PROBS, "fork_greedy"):
            d[m] = math.fsum(p * k for p, k in zip(t[m], w, strict=True)) / 6
        for m in PROBS:
            d[m + "_htr"] = metrics.predict(
                _nll(trees[value.REF][m]), _nll(t[m]), w, arm[:3]
            )["graded_htr"]
        out[arm] = d
    return out


def case_scores(row, trees, hosted, local):
    """One case, 24 arm pairs and six reader rotations, preserving writer ties."""
    for panel in (hosted, local):
        obs.valid(
            panel and all(set(d) == set(value.ARMS) for d in panel.values()),
            "answer coverage",
        )
    obs.valid(set(trees) == set(value.ARMS), "tree coverage")
    totals = defaultdict(Counter)
    at_zero = defaultdict(Counter)
    writers = defaultdict(lambda: defaultdict(Counter))
    target_ties = Counter()
    oracle = Counter()
    ties = Counter()
    zero_ties = Counter()
    unavailable = Counter()
    count = 0
    for w in value.ORIENTATIONS:
        scores = predictions(row, trees, w)
        dist = {a: reward_distribution(t["joint"], w) for a, t in trees.items()}
        for a, b in value.PRIMARY:
            count += 1
            left, right = scores[a], scores[b]
            targets = {}
            for name, panel in (("hosted", hosted), ("local", local)):
                targets[name] = {}
                for generator, answers in panel.items():
                    t = value.sign(
                        value.weighted(answers[a], w) - value.weighted(answers[b], w)
                    )
                    targets[name][generator] = (t, int(t == 0))
            # Use the same binary64 marginal as the predictor. Agreement at
            # zero margin is therefore a construction check, not validation.
            t = value.sign(left["marginal"] - right["marginal"])
            targets["expected"] = {"mean": (t, int(t == 0))}
            targets["draws"] = {"independent": draw_target(dist[a], dist[b])}
            directions = {}
            for m in METHODS:
                p = value.direction(left[m], right[m], MARGIN)
                z = value.direction(left[m], right[m], 0)
                unavailable[m] += int(p is None)
                ties[m] += int(p == 0)
                zero_ties[m] += int(z == 0)
                directions[m] = (p or 0, z or 0)
            for name, observations in targets.items():
                target_ties[name] += fmean(u for _, u in observations.values())
                oracle[name] += fmean(abs(s) for s, _ in observations.values())
                for gen, (s, _) in observations.items():
                    for m, (p, z) in directions.items():
                        writers[name][gen][m] += p * s
                        totals[name][m] += p * s
                        at_zero[name][m] += z * s
    obs.valid(count == 144, "primary pair count")

    def tab(v, n):
        return {m: 0.5 + 0.5 * v[m] / n for m in METHODS}

    out = {
        "ties": dict(ties),
        "zero_ties": dict(zero_ties),
        "omitted": dict(unavailable),
        "predictions_per_method": count,
    }
    for name in TARGETS:
        n = count * len(writers[name])
        out[name] = {
            "primary": tab(totals[name], n),
            "zero_margin": tab(at_zero[name], n),
            "by_writer": {k: tab(v, count) for k, v in writers[name].items()},
            "target_tie_fraction": target_ties[name] / count,
            "oracle": 0.5 + 0.5 * oracle[name] / count,
            "comparisons": n,
        }
    return out


def summarize(cases):
    """Aggregate over cases with the same paired diagnostics as the main study."""
    obs.valid(bool(cases), "empty panel")
    out = {}
    for name in TARGETS:
        rows = {k: v[name] for k, v in cases.items()}
        generators = tuple(next(iter(rows.values()))["by_writer"])
        obs.valid(
            all(d["by_writer"].keys() == set(generators) for d in rows.values()),
            "writer mismatch",
        )

        def mean_table(tables):
            return {m: fmean(t[m] for t in tables) for m in METHODS}

        summary = {
            k: mean_table([r[k] for r in rows.values()])
            for k in ("primary", "zero_margin")
        }
        summary["by_writer"] = {
            g: mean_table([r["by_writer"][g] for r in rows.values()])
            for g in generators
        }
        summary["comparisons"] = sum(r["comparisons"] for r in rows.values())
        for k in ("target_tie_fraction", "oracle"):
            summary[k] = fmean(r[k] for r in rows.values())
        summary["htr_minus"] = {
            m: obs.describe(
                {
                    cid: r["primary"]["graded_htr"] - r["primary"][m]
                    for cid, r in rows.items()
                }
            )
            for m in METHODS
            if m != "graded_htr"
        }
        out[name] = summary
    diag = {
        k: {m: sum(c[k][m] for c in cases.values()) for m in METHODS}
        for k in ("ties", "zero_ties", "omitted")
    }
    diag["predictions_per_method"] = sum(
        c["predictions_per_method"] for c in cases.values()
    )
    out["diagnostics"] = diag
    return out


def _local(rows, expected):
    replies = {}
    for r in rows:
        k = r["id"]
        obs.valid(
            k in expected
            and k not in replies
            and isinstance(r["text"], str)
            and type(r["completed"]) is bool,
            "local greedy alignment",
        )
        replies[k] = {"text": r["text"], "end": "stop" if r["completed"] else "length"}
    obs.valid(set(replies) == expected, "local greedy coverage")
    return replies


def replay():
    cases = design.cases()
    hosted, _ = value.make_observed(obs.panel_data("value", design.requests()), cases)
    raw = gzip.decompress(obs.read_member("local/q3_forks.jsonl.gz"))
    with tempfile.TemporaryDirectory() as d:
        anchors = Path(d) / "anchors.json"
        fixed = Path(d) / "q3.jsonl.gz"
        anchors.write_bytes(obs.encode([design.anchor(c) for c in cases]))
        fixed.write_bytes(obs.read_member("traces/q3.jsonl.gz"))
        _, records = ua.read(fixed, anchors)
        receipt, _ = fu.verify(raw, *fu.panel(anchors, fixed))
    obs.valid(
        receipt == json.loads((ua.HERE / fu.RECEIPT).read_bytes()), "fork receipt"
    )
    forks = [
        json.loads(line, object_pairs_hook=ua.unique) for line in raw.splitlines()[1:]
    ]
    trees = {r["id"]: tree(r["logp"], r["truth"]) for r in forks}
    obs.valid(len(trees) == len(forks) == 1536, "fork coverage")
    greedy = _local(
        json.loads(
            obs.read_member("local/q3_replies.json"), object_pairs_hook=ua.unique
        ),
        set(trees),
    )
    local, _ = value.make_observed({"q3": greedy}, cases)
    result = {}
    for case, row in zip(cases, records, strict=True):
        cid = case["id"]
        obs.valid(row["id"] == cid and cid not in result, "case alignment")
        current = {a: trees[cid + "." + a] for a in value.ARMS}
        result[cid] = case_scores(row, current, hosted[cid], local[cid])
    out = summarize(result)
    # Post-hoc decoder control. The target uses only the reached A/B branch at
    # each decision. Exclude predictors built from these very same probabilities.
    constrained = {
        case["id"]: {
            "grammar": {
                a: trees[case["id"] + "." + a]["fork_greedy"] for a in value.ARMS
            }
        }
        for case in cases
    }
    control = value.evaluate(records, cases, constrained)
    reached_ties = 0
    for r in forks:
        prefix = ""
        for action in trees[r["id"]]["choices"]:
            a, b = r["logp"][prefix]
            reached_ties += int(a == b)
            obs.valid(action == int(b > a), "reached greedy action")
            prefix += "AB"[action]
    out["constrained_greedy"] = {
        "exact_ties_reached": reached_ties,
        "decisions": 3 * len(forks),
        "fraction_correct": fmean(
            v for tree_row in trees.values() for v in tree_row["fork_greedy"]
        ),
        "primary": control["utility"]["primary"],
        "zero_margin": control["zero_margin"],
        "htr_minus_raw": control["htr_minus"]["raw_full"],
        "ties": control["target_ties"],
        "comparisons": control["primary_count_including_roles"],
    }
    diag = out["diagnostics"]
    diag["archive"] = {
        k: receipt[k]
        for k in (
            "rows",
            "forks",
            "observed_log_probs",
            "true_path_comparisons",
            "mean_abs_logp_drift",
            "max_abs_logp_drift",
        )
    }
    diag["mean_abs_truth_prefix_minus_marginal"] = [
        fmean(abs(t["truth_prefix"][i] - t["marginal"][i]) for t in trees.values())
        for i in range(3)
    ]
    diag["mean_abs_choice_token_minus_truth_prefix"] = [
        fmean(abs(t["choice_token"][i] - t["truth_prefix"][i]) for t in trees.values())
        for i in range(3)
    ]
    allowed = [a for t in trees.values() for a in t["allowed"]]
    diag["allowed_mass"] = {"mean": fmean(allowed), "min": min(allowed)}
    actions = [
        (a, b)
        for k, t in trees.items()
        for a, b in zip(t["choices"], obs.action_bits(greedy[k]), strict=True)
    ]
    diag["greedy_action_agreement"] = {
        "scheduled": len(actions),
        "resolved": sum(b is not None for a, b in actions),
        "equal": sum(a == b for a, b in actions),
    }
    return out


if __name__ == "__main__":
    obs.dump(replay())
