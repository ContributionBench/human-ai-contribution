"""Audit history routing and compare fixed-answer executions of the same Q3 paths."""

import argparse
import base64
import gzip
import json
import math
import re
from pathlib import Path
from statistics import correlation, mean, median

import fork_units as f
import greedy_units as greedy
import unit_archive as u
from empty_units import identity


def read(path, anchors_path):
    return u.read(path, anchors_path)


def histories(nodes, n):
    """Recover the exact sequence-indexed KV histories without using trie routes."""
    tracks = [[] for _ in range(n)]
    for i, (token, pos, ids, _) in enumerate(nodes):
        u.require(ids and len(ids) == len(set(ids)), "invalid sequence membership")
        parents = set()
        for sid in ids:
            u.require(
                0 <= sid < n and pos == len(tracks[sid]),
                "missing or duplicated position",
            )
            if pos:
                parents.add(tracks[sid][-1][0])
            tracks[sid].append((i, token))
        u.require(len(parents) <= 1, "merged distinct histories")
    return tracks


def audit_fixed(header, records):
    paths, _ = u.paths_for(records)
    total = 0
    for start, end, nodes, routes in u.pack(
        paths, header.get("path_limit", u.MAX_PATHS)
    ):
        tracks = histories(nodes, end - start)
        for (prefix, target), route, track in zip(
            paths[start:end], routes, tracks, strict=True
        ):
            u.require(
                tuple(t for _, t in track) == prefix + target[:-1],
                "different conditioning history",
            )
            expected = [
                (idx, t)
                for (idx, _), t in zip(track[len(prefix) - 1 :], target, strict=True)
            ]
            u.require(
                route == expected and all(t in nodes[idx][3] for idx, t in route),
                "wrong target or position",
            )
            total += len(route)
    u.require(
        total == header["counts"]["unique_path_positions"],
        "incomplete target positions",
    )
    return total


def summary(a, b):
    u.require(len(a) == len(b) > 0, "incomplete comparison")
    delta = [y - x for x, y in zip(a, b, strict=True)]
    change = [abs(d) for d in delta]
    return {
        "n": len(delta),
        "signed_change": mean(delta),
        "mean_absolute": mean(change),
        "median_absolute": median(change),
        "max_absolute": max(change),
        "identical": sum(d == 0 for d in delta),
        "pearson": correlation(a, b) if len(set(a)) > 1 and len(set(b)) > 1 else None,
    }


def compare(first, second):
    """Accept two previously validated (header, records) tuples from unit_archive.read."""
    h, a = first
    g, b = second
    u.require(
        h["model"] == "q3"
        and h.get("path_limit", u.MAX_PATHS) == 144
        and g["path_limit"] == 32,
        "layout contrast",
    )

    def drop(meta, keys):
        return {k: v for k, v in meta.items() if k not in keys}

    keys = {"plan", "path_limit", "logit_row_audit"}
    u.require(drop(h, keys) == drop(g, keys), "different evaluator settings")
    for r, s in zip(a, b, strict=True):
        u.require(
            drop(r, {"losses", "unit_losses"}) == drop(s, {"losses", "unit_losses"}),
            "input mismatch",
        )
    audit = g["logit_row_audit"]
    u.require(
        audit["checked"] == sum(batch[3] for batch in g["plan"]), "logit audit coverage"
    )

    def aligned(records, field, index=None):
        if index is None:
            return [
                v for row in records for k in sorted(row[field]) for v in row[field][k]
            ]
        return [row[field][k][index] for row in records for k in sorted(row[field])]

    def totals(records):
        return [
            math.fsum(row["losses"][k])
            for row in records
            for k in sorted(row["losses"])
        ]

    def report(field, index=None):
        return summary(aligned(a, field, index), aligned(b, field, index))

    return {
        "source_sha256": h["source_sha256"],
        "checkpoint_sha256": h["checkpoint_sha256"],
        "execution_sha256": [identity(h, a), identity(g, b)],
        "threads": h["threads"],
        "batches": [len(h["plan"]), len(g["plan"])],
        "nodes": [sum(p[2] for p in j["plan"]) for j in (h, g)],
        "action_histories_checked": [audit_fixed(h, a), audit_fixed(g, b)],
        "alternate_logit_row_audit": audit,
        "per_token_nats": report("losses"),
        "per_unit_nats": report("unit_losses"),
        "per_path_nats": summary(totals(a), totals(b)),
        "by_unit": [report("unit_losses", k) for k in range(4)],
        "by_decision_token": [report("losses", k) for k in f.POSITIONS],
    }


def branch_diagnostics(first, second, raw_forks, inputs):
    """Check the emitted histories and compare the same true continuation across layouts."""
    rows, suffixes, _, _ = inputs
    receipt, _ = f.verify(raw_forks, *inputs)
    _, *forks = map(json.loads, raw_forks.splitlines())
    count = 0
    for _, batch, nodes, routes in f.groups(rows, suffixes):
        tracks = histories(nodes, 4 * len(batch))
        for i, (row, route) in enumerate(zip(batch, routes, strict=True)):
            for j, key in enumerate(f.PRIORS):
                idx1, t1 = route[2 * j]
                idx2, t2 = route[2 * j + 1]
                depth = len(key)
                u.require(
                    idx1 == idx2 and (t1, t2) == (46623, 54526), "wrong choice IDs"
                )
                history = (
                    row["prompt_ids"]
                    + suffixes[key + "A" * (3 - depth)][: 1 + 3 * depth]
                )
                for offset, continuation in enumerate(f.PRIORS[3:]):
                    if not continuation.startswith(key):
                        continue
                    track = tracks[4 * i + offset]
                    u.require(
                        track[len(history) - 1][0] == idx1
                        and [t for _, t in track[: len(history)]] == history,
                        "incorrect prior or position",
                    )
                count += 1
    u.require(count == receipt["forks"], "fork coverage")

    def truth_scores(records):
        return {
            r["id"] + "." + mask: [-values[p] for p in f.POSITIONS]
            for r in records
            for mask, values in r["losses"].items()
        }

    original = truth_scores(first[1])
    alternate = truth_scores(second[1])
    results = []
    for k in range(3):
        x = [original[r["id"]][k] for r in forks]
        y = [alternate[r["id"]][k] for r in forks]
        z = [r["logp"][r["truth"][:k]]["AB".index(r["truth"][k])] for r in forks]
        mass = [
            math.fsum(math.exp(v) for v in lp)
            for r in forks
            for prior, lp in r["logp"].items()
            if len(prior) == k
        ]
        results.append(
            {
                "line": k + 1,
                "canonical_choice_mass": {
                    "n": len(mass),
                    "mean": mean(mass),
                    "median": median(mass),
                    "below_one_percent": sum(v < 0.01 for v in mass),
                },
                "true_logp_original_vs_fork": summary(x, z),
                "true_logp_alternate_vs_fork": summary(y, z),
            }
        )
    return {
        "forks_verified": count,
        "archive_sha256": receipt["archive_sha256"],
        "by_line": results,
    }


def opening_diagnostics(raw, inputs):
    """Compare unrestricted openings with canonical token and byte events."""
    receipt, _ = greedy.verify(raw, *inputs)
    meta, *records = map(json.loads, raw.splitlines())
    pieces = {
        int(k): base64.b64decode(v, validate=True)
        for k, v in meta["piece_base64"].items()
    }
    initial = [r["generated_ids"] for r in records]

    def starts(path, expected):
        return [pieces.get(t) for t in path[: len(expected)]] == expected

    return {
        "generated_sha256": receipt["generated_sha256"],
        "rows": len(records),
        "initial_digit_one": sum(starts(ids, [b"1"]) for ids in initial),
        "one_then_standalone_equals": sum(starts(ids, [b"1", b"="]) for ids in initial),
        "one_then_canonical_choice": sum(
            starts(ids, [b"1", b"=A"]) or starts(ids, [b"1", b"=B"]) for ids in initial
        ),
        "canonical_decoded_prefix": sum(
            r["text"].startswith(("1=A", "1=B")) for r in records
        ),
        "leading_assignment_with_spacing": sum(
            bool(re.match(r"1\s*[:=]\s*[AB]\b", r["text"])) for r in records
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    for name in ("anchors", "original", "alternate", "forks", "greedy"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    first, second = (
        read(path, args.anchors) for path in (args.original, args.alternate)
    )
    fixed = compare(first, second)
    audit = branch_diagnostics(
        first,
        second,
        gzip.decompress(args.forks.read_bytes()),
        f.panel(args.anchors, args.original),
    )
    opening = opening_diagnostics(
        gzip.decompress(args.greedy.read_bytes()),
        greedy.schedule(args.anchors, args.original),
    )
    print(
        json.dumps(
            {"fixed": fixed, "branch": audit, "opening": opening},
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
