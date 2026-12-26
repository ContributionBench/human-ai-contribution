"""Order, marker and alphabet crossover. No inference."""

from collections import Counter, defaultdict
from itertools import product
from statistics import fmean

from design import cases, letters, requests
from observations import describe, dump, name_choice, panel_data, usage, valid


def interval(terms):
    return (
        sum(w * y if y is not None else min(w, 0) for w, y in terms),
        sum(w * y if y is not None else max(w, 0) for w, y in terms),
    )


def average(bounds):
    return [fmean(x[j] for x in bounds) for j in (0, 1)]


def analyze(replies):
    counts = Counter()
    results = defaultdict(dict)
    diagnostics = defaultdict(list)
    source_bounds = {}
    used = set()
    for c in cases():
        cells = {}
        for r in letters(c):
            k = r["id"]
            out = replies[k]
            used.add(k)
            a = name_choice(out, r["names"])
            alphabet = "AB" if r["mark"] in "AB" else "XY"
            strict = out["end"] == "stop" and out["text"] in [
                n + "|" + m for n in r["names"] for m in alphabet
            ]
            tagged = strict and out["text"].endswith("|" + r["mark"])
            counts["exact"] += int(strict)
            counts["unresolved"] += int(a is None)
            counts["marker_and_format"] += int(tagged)
            rev, alpha, overlap, slot, directed = map(int, k.split(".")[-1])
            cells[rev, alpha, overlap, slot, directed] = (a, tagged)
        ds = defaultdict(list)
        for rev, alpha, overlap in product(range(2), repeat=3):
            title = "shared" if overlap else "disjoint"
            correct = c["parts"][0]["truth"]
            target = correct ^ rev
            aa, bb = [cells[rev, alpha, overlap, b, 0][0] for b in (0, 1)]
            pair = interval(
                [
                    (1, None if aa is None else int(aa == rev)),
                    (-1, None if bb is None else int(bb == rev)),
                ]
            )
            ds[title + "_free"].append(pair)
            diagnostics[title + "_free_by_" + ("XY" if alpha else "AB")].append(pair)
            a, b = [cells[rev, alpha, overlap, s, 1] for s in (target, 1 - target)]
            ds[title + "_alignment"].append(int(a[0] == correct) - int(b[0] == correct))
            ds[title + "_correct"].append(
                (int(a[0] == correct) + int(b[0] == correct)) / 2
            )
            ds[title + "_strict_correct"].append(
                (int(a[0] == correct and a[1]) + int(b[0] == correct and b[1])) / 2
            )
            ds[title + "_strict_alignment"].append(
                int(a[0] == correct and a[1]) - int(b[0] == correct and b[1])
            )
        for name, x in ds.items():
            if name.endswith("free"):
                lo, hi = average(x)
                results[name + "_low"][c["id"]] = lo
                results[name + "_high"][c["id"]] = hi
            else:
                results[name][c["id"]] = fmean(x)
        for metric in ["alignment", "strict_alignment", "correct", "strict_correct"]:
            results["delta_" + metric][c["id"]] = fmean(ds["shared_" + metric]) - fmean(
                ds["disjoint_" + metric]
            )
        s, d = [average(ds[x + "_free"]) for x in ("shared", "disjoint")]
        lo, hi = s[0] - d[1], s[1] - d[0]
        source_bounds[c["id"]] = [lo, hi]
        results["delta_free_low"][c["id"]] = lo
        results["delta_free_high"][c["id"]] = hi
    valid(set(replies) == used, "label panel")
    return {
        "counts": dict(counts),
        "arms": {k: describe(v) for k, v in results.items()},
        "free_by_alphabet": {k: average(v) for k, v in diagnostics.items()},
        "free_directions": {
            "positive_lower": sum(lo > 0 for lo, hi in source_bounds.values()),
            "negative_upper": sum(hi < 0 for lo, hi in source_bounds.values()),
        },
    }


def replay():
    data = panel_data("label", list(requests()))
    return {"usage": usage(data), "models": {m: analyze(v) for m, v in data.items()}}


if __name__ == "__main__":
    dump(replay())
