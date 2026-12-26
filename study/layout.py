"""One controlled change to local Qwen3 inference, with all responses and tests fixed."""

import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import design
import layout_units
import observations as obs
import unit_archive
import value


def evaluate(first, second, observed):
    methods = [
        "graded_htr",
        "raw_full",
        "positive_support_raw",
        "binary_htr",
        "graded_information",
        "solver_prior",
    ]
    a = defaultdict(dict)
    b = defaultdict(dict)
    dq = {m: Counter() for m in methods}
    for r, s in zip(first, second, strict=True):
        cid = r["id"]
        obs.valid(cid == s["id"], "layout case")
        p, q = value.pred_table(r), value.pred_table(s)
        x, y = (
            value.case_scores(t, observed[cid], 0.02, False)[0]["primary"]
            for t in (p, q)
        )
        for m in methods:
            a[m][cid], b[m][cid] = x[m], y[m]
            for w in value.ORIENTATIONS:
                for left, right in value.PRIMARY:
                    u, v = (
                        value.direction(z[w][left][m], z[w][right][m], 0.02)
                        for z in (p, q)
                    )
                    obs.valid(None not in (u, v), "missing support")
                    dq[m]["total"] += 1
                    dq[m]["unchanged"] += int(u == v)
                    dq[m]["one_tie"] += int((u == 0) != (v == 0))
                    dq[m]["reversed"] += int(u * v < 0)
    return {
        "directions": {k: dict(v) for k, v in dq.items()},
        "first": {k: fmean(v.values()) for k, v in a.items()},
        "repacked": {k: fmean(v.values()) for k, v in b.items()},
        "repacked_minus_first": {
            k: obs.describe({i: b[k][i] - t for i, t in v.items()})
            for k, v in a.items()
        },
        "repacked_htr_minus": {
            k: obs.describe({i: b[value.MAIN][i] - t for i, t in v.items()})
            for k, v in b.items()
            if k != value.MAIN
        },
    }


def replay():
    cases = design.cases()
    observed, _ = value.make_observed(obs.panel_data("value", design.requests()), cases)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        anchors = folder / "anchors.json"
        anchors.write_bytes(obs.encode([design.anchor(c) for c in cases]))

        def load(name):
            path = folder / name
            path.write_bytes(obs.read_member("traces/" + name))
            return unit_archive.read(path, anchors)

        a = load("q3.jsonl.gz")
        b = load("q3_32.jsonl.gz")
        obs.valid(
            a[0].get("path_limit", 144) == 144 and b[0]["path_limit"] == 32,
            "layout contract",
        )
        return {"archive": layout_units.compare(a, b), **evaluate(a[1], b[1], observed)}


if __name__ == "__main__":
    obs.dump(replay())
