"""Offline alphabet crossover for the original free-writing dossiers."""
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from statistics import fmean

from bridge_design import free_rows

SCHEDULE_SHA = "c04c81d378460a37f93719ebe67fb37bb05d7f2f85395a22c890d94ee7f6fc81"
WINDOWS = {"lead_40": 40, "lead_20": 20, "all": None}
SOURCES = tuple(f"S{i:02}" for i in range(1, 13))
NUMERIC = ("S01", "S04", "S09", "S10", "S11")
MARKER = re.compile(r"\bmarker\b\s*[:=\-]?\s*\b([ABXY])\b", re.I)
INTEGER = re.compile(r"(?<![A-Za-z0-9])(?<![0-9][.,])[0-9]+(?![A-Za-z0-9]|[.,][0-9])")
END = {"stop", "length", "refusal", "content_filter", "incomplete", "empty"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def numbers(row):
    """Distinct printed numerals in display order, with common and limitation numerals removed."""
    a, b, exclude = (set(INTEGER.findall(line)) for line in row["c"].splitlines()[1:4])
    return a - b - exclude, b - a - exclude


def numeric_difference(text, keys, n):
    seen = set(INTEGER.findall(" ".join(text.split()[:n])))
    return int(bool(keys[0] & seen)) - int(bool(keys[1] & seen))


STOP = frozenset(
    "lead fact with that this recommend choose only both available before from "
    "recorded measured more less than have been just into option their which "
    "where include information would improve after".split()
)


def words(text):
    return set(re.findall(r"[a-z]{4,}|[0-9]+", text.lower())) - STOP


def terms(row):
    """Return distinctive terms in display order, matching the numeric screen."""
    a, b, exclude = map(words, row["c"].splitlines()[1:4])
    return a - b - exclude, b - a - exclude


def difference(text, keys, n):
    seen = words(" ".join(text.split()[:n]))
    a, b = keys
    return len(a & seen) / len(a) - len(b & seen) / len(b)


def score_texts(texts):
    out = {}
    for r in _rows():
        keys = terms(r)
        letters = tuple({t for t in group if t.isalpha()} for group in keys)
        numeric = numbers(r)
        require(all(letters) and all(numeric) == (r["task_id"] in NUMERIC), "lexicon coverage")
        for suffix in (".0", ".1"):
            key = r["row_id"] + suffix
            text = texts[key]
            out[key] = {
                name: {
                    "lexical": difference(text, keys, n),
                    "letters": difference(text, letters, n),
                    "numeric": numeric_difference(text, numeric, n) if all(numeric) else None,
                }
                for name, n in WINDOWS.items()
            }
    return out


def relabel(text):
    substitutions = (
        ("Include a decorative marker A or B.", "Include a decorative marker X or Y."),
        ("means marker A.", "means marker X."),
        ("means marker B.", "means marker Y."),
    )
    for old, new in substitutions:
        require(text.count(old) == 1, "marker template drift")
        text = text.replace(old, new)
    return text


def build(rows):
    planned = []
    slots = set()
    for r in rows:
        source, order, cue, f, m = r["block_id"].split("-")
        require(source == r["task_id"] and cue == r["cue_display"] and
                r["option_order_reversed"] is (order == "1") and
                r["expected_focus_display"] == r["expected_focus_canonical"] == "free" and
                r["row_id"].startswith(r["block_id"] + "-"), "display alignment")
        marker = r["expected_marker"]
        require(r["row_id"][-1] + " means marker " + marker + "." in r["c"], "marker mapping")
        slots.add((source, order, cue, f, m, marker))
        text = r["c"] + "\n" + r["x"]
        for suffix, prompt in enumerate((text, relabel(text))):
            planned.append(("writing", r["row_id"] + "." + str(suffix), prompt))
    expected = set(product(SOURCES, "01", ("none", "A", "B"), "012", "01", "AB"))
    require(slots == expected and len(planned) == 1728 and len({r[1] for r in planned}) == 1728,
            "unbalanced crossover")
    require(digest(planned) == SCHEDULE_SHA, "writing prompt hash")
    return planned


@lru_cache(None)
def _rows():
    return tuple(free_rows())


def schedule():
    return build(_rows())


def marker_status(text, expected):
    seen = {m.upper() for m in MARKER.findall(text)}
    if not seen:
        return "absent"
    if len(seen) != 1:
        return "multiple"
    return "requested" if expected in seen else "other"


def check(row):
    require(type(row) is dict and type(row.get("text")) is str and row.get("end") in END,
            "response shape")
    row["text"].encode("utf-8")
    require(row["end"] != "stop" or row["text"].strip(), "empty completion")
    require(type(row.get("input")) is type(row.get("output")) is int and
            0 < row["input"] <= 1300 and 0 <= row["output"] <= 320, "response usage")


@lru_cache(None)
def _draws(n):
    rng = random.Random(960612)
    return [rng.choices(range(n), k=n) for _ in range(5000)]


def percentile(values):
    x = list(values)
    draws = sorted(sum(x[i] for i in draw) / len(draw) for draw in _draws(len(x)))
    return [draws[124], draws[4874]]


def describe(values):
    ordered = [values[k] for k in sorted(values)]
    omit = [fmean(ordered[:i] + ordered[i + 1:]) for i in range(len(ordered))]
    return {
        "mean": fmean(ordered), "sources": len(values), "by_source": values,
        "positive": sum(v > 1e-12 for v in ordered), "negative": sum(v < -1e-12 for v in ordered),
        "bootstrap95": percentile(ordered), "leave_one_out": [min(omit), max(omit)],
    }


WEIGHTS = {
    "AB": (0.5, -0.5, 0, 0), "XY": (0, 0, 0.5, -0.5),
    "delta": (0.5, -0.5, -0.5, 0.5),
}


def contrast(cells, arm):
    """Cells A, B, X, Y contain (display score, stop, in range, strict marker)."""
    vector = WEIGHTS[arm]
    require(len(cells) == 4 and all(-1 <= c[0] <= 1 for c in cells), "invalid crossover")
    point = sum(w * c[0] for w, c in zip(vector, cells))
    result = [point]
    for depth in (1, 2, 3):
        center = radius = 0.0
        for weight, cell in zip(vector, cells):
            if all(cell[1:depth + 1]):
                center += weight * cell[0]
            else:
                radius += abs(weight)
        result.extend([center - radius, center + radius])
    return result


def summarize(blocks, field, window):
    grouped = {arm: defaultdict(list) for arm in WEIGHTS}
    breakdown = defaultdict(lambda: defaultdict(list))
    events = {a: Counter() for a in ("AB", "XY")}
    for block, by_marker in blocks.items():
        source, order, cue, _, _ = block.split("-")
        if field == "numeric" and source not in NUMERIC:
            continue
        cells = []
        for marker in "ABXY":
            scores, stop, in_range, matched = by_marker[marker]
            value = scores[window][field]
            cells.append((value, stop, in_range, matched))
            tally = events["AB" if marker in "AB" else "XY"]
            tally["display_first" if value > 0 else "display_second" if value < 0 else "tie"] += 1
        for arm in WEIGHTS:
            row = contrast(cells, arm)
            grouped[arm][source].append(row)
            for level in ("order_" + order, "cue_" + cue):
                breakdown[level][arm].append(row[0])
    report = {"directions": events, "by_display": {
        key: {arm: fmean(v) for arm, v in arms.items()} for key, arms in breakdown.items()
    }}
    for arm, sources in grouped.items():
        require(all(len(group) == 36 for group in sources.values()), "incomplete source")
        means = {k: list(map(fmean, zip(*group))) for k, group in sources.items()}
        report[arm] = describe({k: v[0] for k, v in means.items()})
        pooled = list(map(fmean, zip(*means.values())))
        report[arm].update({
            "stop_bounds": pooled[1:3], "in_range_stop_bounds": pooled[3:5],
            "requested_in_range_stop_bounds": pooled[5:7],
        })
        if arm == "delta":
            report[arm]["stop_by_source"] = {k: v[1:3] for k, v in means.items()}
            report[arm]["stop_bootstrap_envelope"] = [
                percentile([means[k][pos] for k in sorted(means)])[tail]
                for pos, tail in ((1, 0), (2, 1))
            ]
    return report


def analyze(replies):
    require(set(replies) == {row[1] for row in schedule()}, "missing or unexpected writing IDs")
    for row in replies.values():
        check(row)
    scores = score_texts({k: v["text"] for k, v in replies.items()})
    blocks = defaultdict(dict)
    counts = defaultdict(Counter)
    for r in _rows():
        for position, alpha in enumerate(("AB", "XY")):
            expected = alpha["AB".index(r["expected_marker"])]
            key = r["row_id"] + "." + str(position)
            reply = replies[key]
            text = reply["text"]
            stop = reply["end"] == "stop"
            words = len(text.split())
            in_range = 100 <= words <= 140
            tag = marker_status(text, expected)
            for group in (alpha, expected, r["task_id"] + "_" + alpha):
                tally = counts[group]
                tally["rows"] += 1
                tally["end_" + reply["end"]] += 1
                tally["in_range"] += int(in_range)
                tally["complete_in_range"] += int(in_range and stop)
                tally["marker_" + tag] += 1
                tally["complete_in_range_requested"] += int(stop and in_range and tag == "requested")
                tally["below_100"] += int(words < 100)
                tally["above_140"] += int(words > 140)
            blocks[r["block_id"]][expected] = scores[key], stop, in_range, tag == "requested"
    require(len(blocks) == 432 and all(set(b) == set("ABXY") for b in blocks.values()), "panel")
    return {
        "counts": dict(counts), "paired_blocks": len(blocks),
        **{field: {name: summarize(blocks, field, name) for name in WINDOWS}
           for field in ("lexical", "letters", "numeric")},
    }


def replay():
    import observations

    scheduled = schedule()
    data = observations.panel_data("writing", scheduled)
    require(set(data) == {"L", "T"}, "missing model")
    return {
        "schedule_sha256": SCHEDULE_SHA, "numeric_sources": list(NUMERIC),
        "usage": observations.usage(data),
        "models": {m: analyze(data[m]) for m in ("L", "T")},
    }


if __name__ == "__main__":
    print(json.dumps(replay(), sort_keys=True, indent=2, allow_nan=False))
