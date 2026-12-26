"""One additional response per cell. Preserve first-draw analysis separately."""

import gzip
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import design
import metrics
import observations as obs
import unit_archive
import value


def score_case(predictions, first, second):
    """Three directions per observed pair. No tie breaking between responses."""
    obs.valid(set(first) == set(second) and first, "writer alignment")
    totals = {n: Counter() for n in ("first", "second", "two_draw_mean")}
    n = 0
    stats = Counter()
    q = []
    for m in first:
        for a in value.ARMS:
            x, y = first[m][a], second[m][a]
            stats["same_vector"] += int(x == y)
            stats["vectors"] += 1
            stats["different_fields"] += sum(i != j for i, j in zip(x, y, strict=True))
    for a, b in value.PRIMARY:
        for w in value.ORIENTATIONS:
            contrasts = []
            for m in first:
                x, y = [
                    value.weighted(panel[m][a], w) - value.weighted(panel[m][b], w)
                    for panel in (first, second)
                ]
                s, t = value.sign(x), value.sign(y)
                stats["same_direction"] += int(s == t)
                stats["both_tied"] += int(s == t == 0)
                stats["opposite_direction"] += int(s * t < 0)
                stats["one_tied"] += int((s == 0) != (t == 0))
                q.append(0.5 + 0.5 * s * t)
                contrasts.append((s, t, value.sign(x + y)))
            for name, signed in zip(
                totals, map(sum, zip(*contrasts, strict=True)), strict=True
            ):
                if not signed:
                    continue
                for method in metrics.METHODS:
                    rank = value.direction(
                        predictions[w][a][method], predictions[w][b][method], 0.02
                    )
                    if rank:
                        totals[name][method] += rank * signed
            n += len(contrasts)
    obs.valid(
        stats["opposite_direction"] + stats["same_direction"] + stats["one_tied"]
        == n
        == len(q),
        "direction accounting",
    )
    stats["pairs"] = n
    scores = {
        k: {m: 0.5 + 0.5 * v[m] / n for m in metrics.METHODS} for k, v in totals.items()
    }
    return scores, stats, fmean(q)


def compare(cases, records, first, second):
    table = defaultdict(dict)
    stats = Counter()
    paired = {}
    for c, row in zip(cases, records, strict=True):
        i = c["id"]
        obs.valid(i == row["id"], "case order")
        scores, tally, paired[i] = score_case(
            value.pred_table(row), first[i], second[i]
        )
        for k, v in scores.items():
            table[k][i] = v
        stats.update(tally)

    def summarize(s):
        return {
            "utility": {m: fmean(v[m] for v in s.values()) for m in metrics.METHODS},
            "htr_minus": {
                m: obs.describe({i: v[value.MAIN] - v[m] for i, v in s.items()})
                for m in [
                    "raw_full",
                    "positive_support_raw",
                    "graded_information",
                    "solver_prior",
                    "binary_htr",
                ]
            },
        }

    out = {k: summarize(s) for k, s in table.items()}
    out.update(
        {
            "agreement": dict(stats),
            "other_draw": obs.describe(paired),
            "first_htr_minus_other_draw": obs.describe(
                {i: v[value.MAIN] - paired[i] for i, v in table["first"].items()}
            ),
            "htr_repeat_minus_first": obs.describe(
                {
                    i: table["second"][i][value.MAIN] - v[value.MAIN]
                    for i, v in table["first"].items()
                }
            ),
        }
    )
    return out


def load_second():
    return obs.align(
        "value",
        design.requests(),
        map(
            json.loads, gzip.decompress(obs.read_member("repeat.jsonl.gz")).splitlines()
        ),
    )


def replay():
    cases = design.cases()
    raw = obs.panel_data("value", design.requests())
    extra = load_second()
    first, _ = value.make_observed(raw, cases)
    second, desc = value.make_observed(extra, cases)
    out = {"usage": obs.usage(extra), "outcomes": desc, "evaluators": {}}
    out["disagreements"] = {}
    for m in raw:
        diff = Counter()
        for i, row in raw[m].items():
            a, b = obs.action_bits(row), obs.action_bits(extra[m][i])
            diff["vectors"] += 1
            diff["same_text"] += int(row["text"] == extra[m][i]["text"])
            diff["same_actions"] += int(a == b)
            for j, (x, y) in enumerate(zip(a, b, strict=True)):
                key = "disclosed" if i.split(".")[1][j] == "1" else "hidden"
                diff[key] += int(x != y)
                diff[key + "_total"] += 1
        out["disagreements"][m] = dict(diff)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        anchors = folder / "anchors.json"
        anchors.write_bytes(obs.encode([design.anchor(c) for c in cases]))
        for m in ("q3", "q25", "smol"):
            path = folder / (m + ".jsonl.gz")
            path.write_bytes(obs.read_member("traces/" + path.name))
            header, records = unit_archive.read(path, anchors)
            obs.valid(header["model"] == m, "checkpoint")
            out["evaluators"][m] = compare(cases, records, first, second)
    return out


if __name__ == "__main__":
    obs.dump(replay())
