"""Supplementary split by equal group start and equal stored logit positions."""

import json
import math
import tempfile
from pathlib import Path
from statistics import mean

import unit_archive as u


def positions(pair):
    h, records = pair
    u.require(
        all(r["unit_index"] == [0] * 3 + [1] * 3 + [2] * 3 + [3] * 10 for r in records),
        "unexpected Qwen3 target alignment",
    )
    paths, refs = u.paths_for(records)
    result = {}
    for start, _, _, routes in u.pack(paths, h.get("path_limit", u.MAX_PATHS)):
        for i, route in enumerate(routes):
            for row, mask in refs[start + i]:
                key = records[row]["id"], mask
                result[key] = (
                    start,
                    tuple(j for j, _ in route),
                    records[row]["losses"][mask],
                )
    return result


def compare_positions(first, second):
    h, rows = first
    g, other = second
    u.require(
        h["model"] == g["model"] == "q3" and h["source_sha256"] == g["source_sha256"],
        "different model or source",
    )
    u.require(h.get("path_limit", 144) == 144 and g["path_limit"] == 32, "layout pair")
    u.require(u.paths_for(rows) == u.paths_for(other), "different fixed paths")
    x, y = positions(first), positions(second)
    u.require(set(x) == set(y) and len(x) == 1536, "unmatched positions")
    out = {}
    for name, equal in (("same", True), ("different", False)):
        pairs = [(x[k][2], y[k][2]) for k in x if (x[k][:2] == y[k][:2]) is equal]
        u.require(pairs, "empty group")
        out[name] = {
            "paths": len(pairs),
            "equal_entire_path": sum(a == b for a, b in pairs),
            "equal_all_decisions": sum(
                all(a[i] == b[i] for i in (1, 4, 7)) for a, b in pairs
            ),
            "equal_each_decision": [
                sum(a[i] == b[i] for a, b in pairs) for i in (1, 4, 7)
            ],
            "equal_first_three_units": sum(a[:9] == b[:9] for a, b in pairs),
            "mean_abs_path_drift": mean(
                abs(math.fsum(a) - math.fsum(b)) for a, b in pairs
            ),
            "mean_abs_first_decision_drift": mean(abs(a[1] - b[1]) for a, b in pairs),
        }
    return out


def main():
    import design
    import observations as obs

    with tempfile.TemporaryDirectory() as temp:
        anchors = Path(temp) / "anchors.json"
        anchors.write_bytes(obs.encode([design.anchor(c) for c in design.cases()]))
        pairs = []
        for m in ("q3", "q3_32"):
            path = Path(temp) / (m + ".jsonl.gz")
            path.write_bytes(obs.read_member("traces/" + path.name))
            pairs.append(u.read(path, anchors))
        print(
            json.dumps(
                compare_positions(*pairs), sort_keys=True, indent=2, allow_nan=False
            )
        )


if __name__ == "__main__":
    main()
