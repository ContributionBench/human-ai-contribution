"""Recompute label interactions from counts and lexical contrasts from dossier means."""

from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import random
from statistics import fmean
from replay import compare, describe, require

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "study" / "results"
SHA = "410aff3e3bf67262f9ddd97c62794c6fd1653b4e70770ecf496b31a85114eed4"
HEADER = (
    "case_index writer shared mark_first lost_first mark_second lost_second "
    "agree conflict strict_agree strict_conflict exact requested missing"
).split()


def parse(data):
    table = {}
    rows = csv.reader(io.StringIO(data.decode("ascii")), strict=True)
    require(next(rows, None) == HEADER, "wrong columns")
    for row in rows:
        require(
            len(row) == len(HEADER)
            and all(v.isdecimal() and str(int(v)) == v for v in row),
            "expected canonical nonnegative integer counts",
        )
        i, m, s, a, u, b, v, g, h, x, y, exact, marked, lost = map(int, row)
        require(i < 96 and m < 4 and s < 2 and (i, m, s) not in table, "case key")
        require(
            a + u <= 4 and b + v <= 4 and x <= g <= 4 and y <= h <= 4,
            "infeasible outcomes",
        )
        require(
            marked <= exact <= 16 - lost
            and x + y <= marked
            and u + v <= lost <= u + v + 8 - g - h,
            "infeasible strict or missing counts",
        )
        table[i, m, s] = dict(zip(HEADER[3:], map(int, row[3:]), strict=True))
    require(len(table) == 768, "incomplete panel")
    return table


def arm(c):
    # For each mark slot there are four equally weighted option order/alphabet combinations.
    a, b = c["mark_first"], c["mark_second"]
    return {
        "free_low": (a - b - c["lost_second"]) / 4,
        "free_high": (a + c["lost_first"] - b) / 4,
        "alignment": (c["agree"] - c["conflict"]) / 4,
        "correct": (c["agree"] + c["conflict"]) / 8,
        "strict_alignment": (c["strict_agree"] - c["strict_conflict"]) / 4,
        "strict_correct": (c["strict_agree"] + c["strict_conflict"]) / 8,
    }


def labels(table):
    result = {}
    for m, name in enumerate("MLTS"):
        series = defaultdict(list)
        count = Counter()
        for i in range(96):
            d, s = (arm(table[i, m, j]) for j in range(2))
            for j in range(2):
                c = table[i, m, j]
                count.update(
                    exact=c["exact"],
                    marker_and_format=c["requested"],
                    unresolved=c["missing"],
                )
            for key in s:
                series["shared_" + key].append(s[key])
                series["disjoint_" + key].append(d[key])
                alt = {"free_high": "free_low", "free_low": "free_high"}.get(key, key)
                series["delta_" + key].append(s[key] - d[alt])
        result[name] = {
            "counts": dict(count),
            "arms": {k: describe(x) for k, x in series.items()},
        }
    return result


def lexical(report):
    table = {}
    for m in ("L", "T"):
        out = {}
        for w in ("lead_20", "lead_40", "all"):
            src = report[m]["lexical"][w]
            a, b = [src[k]["by_source"] for k in ("AB", "XY")]
            require(
                set(a) == set(b) == {f"S{i:02}" for i in range(1, 13)},
                "missing dossier",
            )
            d = {k: a[k] - b[k] for k in sorted(a)}
            values = list(d.values())
            rng = random.Random(960612)
            boot = sorted(sum(rng.choices(values, k=12)) / 12 for _ in range(5000))
            out[w] = {
                "delta": {
                    "mean": fmean(values),
                    "by_source": d,
                    "bootstrap95": [boot[124], boot[4874]],
                }
            }
        table[m] = {"lexical": out}
    return table


def main():
    data = (HERE / "label_counts.csv").read_bytes()
    require(hashlib.sha256(data).hexdigest() == SHA, "changed table")
    a = json.loads((RESULTS / "label.json").read_bytes())["models"]
    b = json.loads((RESULTS / "bridge.json").read_bytes())["models"]
    l = compare(labels(parse(data)), a)
    w = compare(lexical(b), b)
    print(
        f"Verified {l} label values from numerical counts and {w} lexical values from dossier means."
    )


if __name__ == "__main__":
    main()
