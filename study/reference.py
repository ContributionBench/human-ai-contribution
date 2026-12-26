"""Compare pooled and weighted scores under task-matched and empty-user baselines."""

import gzip
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import design
import empty_units
import metrics
import observations as obs
import value

METHODS = ("graded_htr", "raw_full", "positive_support_raw", "graded_information")


def table(row, empty):
    loss = row["unit_losses"]
    out = {}
    for w in value.ORIENTATIONS:
        arms = {}
        for arm in value.ARMS:
            scores = {}
            for key, ref in (("task", loss["0000"]), ("empty", empty)):
                data = metrics.predict(ref, loss[arm], w, arm[:3])
                for method in METHODS:
                    z = data[method]
                    obs.valid(z is not None, "reference support")
                    scores[key + "_" + method] = z
            arms[arm] = scores
        out[w] = arms
    return out


def compare(answers, records, blank):
    clusters = defaultdict(dict)
    counts = Counter()
    for row in records:
        i = row["id"]
        pred = table(row, blank[i])
        observed = answers[i]
        signed = Counter()
        for w, arms in pred.items():
            for a, b in value.PRIMARY:
                y = sum(
                    value.sign(value.weighted(r[a], w) - value.weighted(r[b], w))
                    for r in observed.values()
                )
                d = {k: t - arms[b][k] for k, t in arms[a].items()}
                # Changing a positive common denominator cannot change raw ordering.
                obs.valid(
                    value.sign(d["task_raw_full"]) == value.sign(d["empty_raw_full"]),
                    "pooled direction changed",
                )
                counts["predictions"] += 1
                for method, gap in d.items():
                    if abs(abs(gap) - 0.02) < 1e-12:
                        counts["near_threshold"] += 1
                    if gap == 0:
                        counts["exact_tie_" + method] += 1
                    if abs(gap) <= 0.02:
                        counts["tie_" + method] += 1
                    signed[method] += y * value.sign(gap, 0.02)
                    signed["zero_" + method] += y * value.sign(gap)
        for k, z in signed.items():
            clusters[k][i] = 0.5 + 0.5 * z / (144 * len(observed))
    contrasts = [
        ("task_graded_htr", "empty_raw_full"),
        ("empty_graded_htr", "empty_raw_full"),
        ("empty_graded_htr", "task_graded_htr"),
        ("task_graded_htr", "task_raw_full"),
    ]
    return {
        "utility": {k: fmean(v.values()) for k, v in clusters.items()},
        "counts": dict(counts),
        "deltas": {
            z + a + "_minus_" + b: obs.describe(
                {i: x - clusters[z + b][i] for i, x in clusters[z + a].items()}
            )
            for z in ("", "zero_")
            for a, b in contrasts
        },
    }


def load(cases):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        anchors = folder / "anchors.json"
        anchors.write_bytes(obs.encode([design.anchor(c) for c in cases]))
        for model in empty_units.MODELS:
            name = model + ".jsonl.gz"
            (folder / name).write_bytes(obs.read_member("traces/" + name))
        fixed = empty_units.load_fixed(anchors, folder)
        receipt, empty = empty_units.verify(
            gzip.decompress(obs.read_member("local/empty.jsonl.gz")), anchors, fixed
        )
        obs.valid(
            receipt == json.loads((obs.ROOT / "empty_receipt.json").read_bytes()),
            "empty verification",
        )
        return {k: (r, empty[k]) for k, (h, r) in fixed.items()}


def replay():
    cases = design.cases()
    answers, _ = value.make_observed(obs.panel_data("value", design.requests()), cases)
    return {k: compare(answers, *args) for k, args in load(cases).items()}


if __name__ == "__main__":
    obs.dump(replay())
