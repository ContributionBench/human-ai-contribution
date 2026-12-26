"""Post-hoc label-format diagnostics. Keep the original crossover results unchanged."""

import re
from collections import Counter, defaultdict
from itertools import product
from statistics import fmean

import design
import observations as obs

PARSERS = ("main", "first_name", "name_or_letter")
FIELDS = (
    "rows", "non_stop", "unique_name", "unresolved", "exact_requested",
    "spaced_requested", "numeric_rhs", "numeric_chosen", "numeric_other",
    "numeric_both", "numeric_neither", "numeric_no_name",
    "letter_for_name", "letter_remapped",
)


def numeric_type(rhs, choice, offers):
    """Match printed offer components, including tariff parameters and interval endpoints."""
    if choice is None:
        return "no_name"
    digits = rhs.lstrip("0") or "0"

    def found(i):
        offered = offers[i]
        components = offered if isinstance(offered, (list, tuple)) else [offered]
        return digits in {str(x) for x in components}

    picked, alternate = found(choice), found(1 - choice)
    return ("both" if alternate else "chosen") if picked else ("other" if alternate else "neither")


def classify(row, reply, offers):
    """Diagnostics can overlap. Never infer the option from the requested mark."""
    text = reply["text"]
    choice = obs.name_choice(reply, row["names"])
    tags = Counter(rows=1, unresolved=int(choice is None), unique_name=int(choice is not None))
    if reply["end"] != "stop":
        tags["non_stop"] = 1
        return dict.fromkeys(PARSERS), tags

    left, bar, right = text.partition("|")
    names = row["names"]
    first = None
    remapped = None
    if bar:
        words = re.findall(r"(?<!\w)[a-z]+(?!\w)", left)
        first = next((names.index(w) for w in words if w in names), None)
    if bar and "|" not in right:
        lhs, rhs = left.strip(), right.strip()
        if lhs in names and rhs == row["mark"]:
            exact = text == lhs + "|" + rhs
            tags["exact_requested" if exact else "spaced_requested"] = 1
        if re.fullmatch(r"[0-9]+", rhs):
            tags["numeric_rhs"] = 1
            tags["numeric_" + numeric_type(rhs, choice, offers)] = 1
        if re.fullmatch("[ABXYabxy]", lhs):
            tags["letter_for_name"] = 1
            alphabet = "AB" if row["mark"] in "AB" else "XY"
            if (lhs.upper() in row["options"] and re.fullmatch("[ABXYabxy]", rhs)
                    and rhs.upper() in alphabet):
                remapped = row["options"].index(lhs.upper()) ^ row["reverse"]
                tags["letter_remapped"] = 1
    return {
        "main": choice,
        "first_name": first,
        "name_or_letter": first if first is not None else remapped,
    }, tags


def compact(values):
    result = obs.describe(values)
    return {k: result[k] for k in ("mean", "bootstrap95")}


def strict_summary(by_case):
    """Selected complete free blocks, each with all four requested exact replies."""
    sizes = {k: len(v) for k, v in by_case.items()}
    retained = {k: rows for k, rows in by_case.items() if rows}
    hist = Counter(sizes.values())
    output = {
        "cases": len(sizes), "retained_cases": len(retained),
        "blocks": 4 * len(sizes), "retained_blocks": sum(sizes.values()),
        "cases_by_retained_blocks": {str(i): hist[i] for i in range(5)},
        "retained_by_case_in_design_order": list(sizes.values()),
        "block_weighted": None, "case_weighted": None,
    }
    if not retained:
        return output
    output["block_weighted"] = {
        key: fmean(row[key] for rows in retained.values() for row in rows)
        for key in ("shared", "disjoint", "delta")
    }
    output["case_weighted"] = {
        key: fmean(fmean(row[key] for row in rows) for rows in retained.values())
        for key in ("shared", "disjoint", "delta")
    }
    return output


def directed_summary(table):
    results = {}
    for parser in PARSERS:
        metrics = table[parser]
        record = {k: compact(v) for k, v in metrics.items()}
        if parser != "main":
            record["minus_main"] = {
                key: compact({k: v - table["main"][key][k] for k, v in metrics[key].items()})
                for key in ("delta_accuracy", "delta_alignment")
            }
        results[parser] = record
    return results


def analyze(replies):
    cases = design.cases()
    expected = {r["id"] for c in cases for r in design.letters(c)}
    obs.valid(len(expected) == 32 * len(cases) and set(replies) == expected, "label schedule")
    counts = defaultdict(Counter)
    by_case = {}
    directed = {p: defaultdict(dict) for p in PARSERS}
    for case in cases:
        cid = case["id"]
        by_case[cid] = []
        fields = case["parts"][0]
        truth = fields["truth"]
        cells = {}
        for r in design.letters(case):
            y = replies[r["id"]]
            obs.valid(
                isinstance(y.get("text"), str) and y.get("end") in
                ("stop", "length", "refusal", "content_filter", "incomplete", "empty")
                and (y["end"] != "stop" or y["text"].strip()),
                "invalid response",
            )
            parsed, tags = classify(r, y, fields["offers"])
            mode = "objective" if r["directed"] else "free"
            family = "shared" if r["overlap"] else "disjoint"
            counts[mode + "_" + family].update(tags)
            key = r["reverse"], r["options"], r["overlap"], r["requested"], r["directed"]
            obs.valid(key not in cells, "duplicate cell")
            cells[key] = parsed, bool(tags["exact_requested"])
        per_role = {p: defaultdict(list) for p in PARSERS}
        for rev, alphabet in product((0, 1), ("AB", "XY")):
            free = {}
            aligned = truth ^ rev
            for shared, arm in enumerate(("disjoint", "shared")):
                a, b = [cells[rev, alphabet, shared, slot, 0] for slot in (0, 1)]
                if a[1] and b[1]:
                    free[arm] = int(a[0]["main"] == rev) - int(b[0]["main"] == rev)
                x, y = [cells[rev, alphabet, shared, slot, 1][0] for slot in (aligned, 1 - aligned)]
                for parser in PARSERS:
                    i, j = int(x[parser] == truth), int(y[parser] == truth)
                    per_role[parser][arm + "_accuracy"].append((i + j) / 2)
                    per_role[parser][arm + "_alignment"].append(i - j)
            if len(free) == 2:
                free["delta"] = free["shared"] - free["disjoint"]
                by_case[cid].append(free)
        for parser, metrics in per_role.items():
            for key, values in metrics.items():
                obs.valid(len(values) == 4, "objective arms")
                directed[parser][key][cid] = fmean(values)
            for key in ("accuracy", "alignment"):
                ds = directed[parser]
                ds["delta_" + key][cid] = ds["shared_" + key][cid] - ds["disjoint_" + key][cid]
    for tally in counts.values():
        obs.valid(tally["rows"] == len(cases) * 8 == tally["unique_name"] + tally["unresolved"],
                  "format accounting")
        obs.valid(tally["numeric_rhs"] == sum(tally["numeric_" + k]
                  for k in ("chosen", "other", "both", "neither", "no_name")), "numeric accounting")
    return {
        "counts": {k: {f: total[f] for f in FIELDS} for k, total in counts.items()},
        "strict_free": strict_summary(by_case),
        "directed": directed_summary(directed),
    }


def replay():
    data = obs.panel_data("label", list(design.requests()))
    obs.valid(set(data) == set("MLTS"), "label model coverage")
    return {"models": {m: analyze(data[m]) for m in "MLTS"}}


if __name__ == "__main__":
    obs.dump(replay())
