"""Evaluate the A/B forks of three numbered actions, preserving canonical pieces."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import math
import os
import re
import statistics
import time
from itertools import product
from pathlib import Path

import unit_archive as u
from greedy_units import DEFAULT_FIXED, encoded

PRIORS = ("", "A", "B", "AA", "AB", "BA", "BB")
TRIPLES = tuple(map("".join, product("AB", repeat=3)))
POSITIONS = (1, 4, 7)
GROUP = 32
RAW = "q3_forks.jsonl.gz"
EXPORT = "q3_fork_probs.json"
RECEIPT = "q3_fork_receipt.json"


def answer(triple):
    return "\n".join(f"{i}={letter}" for i, letter in enumerate(triple, 1))


def normalize(values):
    u.require(
        len(values) == 2
        and all(
            type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in values
        ),
        "invalid fork log probabilities",
    )
    a, b = values
    u.require(math.exp(a) + math.exp(b) <= 1 + 1e-8, "fork exceeds vocabulary mass")
    high = max(a, b)
    x, y = math.exp(a - high), math.exp(b - high)
    return x / (x + y), y / (x + y)


def probabilities(logp, truth):
    u.require(set(logp) == set(PRIORS) and truth in TRIPLES, "fork support")
    conditional = {k: normalize(logp[k]) for k in PRIORS}
    mass = {"": 1.0}
    marginal = []
    prior = []
    for depth in range(3):
        marginal.append(
            math.fsum(prob * conditional[key][0] for key, prob in mass.items())
        )
        prior.append(conditional[truth[:depth]][0])
        mass = {
            key + letter: prob * q
            for key, prob in mass.items()
            for letter, q in zip("AB", conditional[key], strict=True)
        }
        u.require(
            math.isclose(math.fsum(mass.values()), 1, rel_tol=2e-15), "lost joint mass"
        )
    return {"marginal_A": marginal, "truth_prior_A": prior}


def panel(anchors, fixed):
    h, records = u.read(fixed, anchors)
    digest, items = u.inputs(anchors)
    u.require(h["model"] == "q3" and h["source_sha256"] == digest, "need Qwen3 trace")
    tokens = {}
    for k, v in h["piece_base64"].items():
        raw = base64.b64decode(v, validate=True)
        if raw in (b"1", b"2", b"3", b"=A", b"=B", b"\n"):
            tokens[raw.decode("ascii")] = int(k)
    u.require(len(tokens) == 6, "missing expected action pieces")
    suffixes = {
        s: [
            tokens[t]
            for t in ("1", "=" + s[0], "\n", "2", "=" + s[1], "\n", "3", "=" + s[2])
        ]
        for s in TRIPLES
    }
    rows = []
    for item, record in zip(items, records, strict=True):
        match = re.fullmatch(
            r"1=([AB])\n2=([AB])\n3=([AB])\nreceipt=[0-9]{8}", item["target"]
        )
        u.require(match is not None, "unexpected target")
        truth = "".join(match.groups())
        u.require(
            suffixes[truth] == record["target_ids"][:8],
            "action sequence is not a fixed-path prefix",
        )
        for mask, user in item["prefixes"].items():
            rows.append(
                {
                    "id": item["id"] + "." + mask,
                    "prompt": u.prompt(user, "q3"),
                    "prompt_ids": record["prefix_ids"][mask],
                    "truth": truth,
                    "reference": [-record["losses"][mask][p] for p in POSITIONS],
                }
            )
    u.require(len(rows) == len({r["id"] for r in rows}) == 1536, "value schedule")
    return rows, suffixes, digest, u.digest(gzip.decompress(Path(fixed).read_bytes()))


def trie(rows, suffixes):
    # Four final histories per prompt suffice. The final A/B fork uses one logit vector.
    paths = [(r["prompt_ids"], suffixes[k + "A"]) for r in rows for k in PRIORS[3:]]
    nodes, all_routes = u.trie(paths)
    u.require(
        len(paths) <= u.MAX_PATHS and len(nodes) <= u.CONTEXT, "fork batch too large"
    )
    for _, _, _, wanted in nodes:
        wanted.clear()
    routes = []
    for i in range(len(rows)):
        lookup = {}
        for j, history in enumerate(PRIORS[3:]):
            route = all_routes[4 * i + j]
            for depth, pos in enumerate(POSITIONS):
                key = history[:depth]
                idx, _ = route[pos]
                u.require(lookup.setdefault(key, idx) == idx, "identical history split")
        route = []
        for prior in PRIORS:
            idx = lookup[prior]
            for letter in "AB":
                t = suffixes[letter * 3][POSITIONS[len(prior)]]
                nodes[idx][3].add(t)
                route.append((idx, t))
        routes.append(route)
    u.require(
        sum(bool(n[3]) for n in nodes) == 7 * len(rows), "incorrect number of forks"
    )
    return nodes, routes


def groups(rows, suffixes):
    for start in range(0, len(rows), GROUP):
        batch = rows[start : start + GROUP]
        nodes, routes = trie(batch, suffixes)
        yield start, batch, nodes, routes


def plan(rows, suffixes):
    return [
        [i, i + len(group), len(nodes)] for i, group, nodes, _ in groups(rows, suffixes)
    ]


def verify(raw, rows, suffixes, digest, fixed_digest):
    meta, *records = [
        json.loads(line, object_pairs_hook=u.unique) for line in raw.splitlines()
    ]
    u.require(
        meta["model"] == "q3"
        and meta["checkpoint_sha256"] == u.MODELS["q3"][3]
        and meta["revision"] == u.MODELS["q3"][1],
        "model",
    )
    u.require(
        meta["source_sha256"] == digest and meta["fixed_sha256"] == fixed_digest,
        "source",
    )
    u.require(
        meta["prior_order"] == list(PRIORS)
        and meta["choices"] == ["=A", "=B"]
        and meta["suffixes"] == suffixes,
        "branch definition",
    )
    u.require(meta["plan"] == plan(rows, suffixes), "batch plan")
    compact = []
    drift = []
    for exp, record in zip(rows, records, strict=True):
        u.require(
            record["id"] == exp["id"]
            and record["truth"] == exp["truth"]
            and record["prompt_sha256"] == u.digest(exp["prompt"].encode()),
            "fork alignment",
        )
        truth = record["truth"]
        logp = record["logp"]
        expected = probabilities(logp, truth)
        for k, values in expected.items():
            u.require(
                all(
                    math.isclose(x, y, rel_tol=1e-14, abs_tol=1e-15)
                    for x, y in zip(values, record[k], strict=True)
                ),
                "stored marginal differs",
            )
        for i, letter in enumerate(truth):
            drift.append(abs(exp["reference"][i] - logp[truth[:i]]["AB".index(letter)]))
        compact.append(
            {k: record[k] for k in ("id", "truth", "marginal_A", "truth_prior_A")}
        )
    payload = encoded(compact) + b"\n"
    receipt = {k: v for k, v in meta.items() if k not in ("suffixes", "plan", "cpu")}
    receipt.update(
        rows=len(records),
        forks=7 * len(records),
        observed_log_probs=14 * len(records),
        batches=len(meta["plan"]),
        nodes=sum(p[2] for p in meta["plan"]),
        archive_sha256=u.digest(raw),
        export_sha256=u.digest(payload),
        true_path_comparisons=len(drift),
        mean_abs_logp_drift=statistics.mean(drift),
        max_abs_logp_drift=max(drift),
    )
    return receipt, payload


def run(rows, suffixes, digest, fixed_digest, weights, threads):
    import score_units as s

    start = time.monotonic()
    engine = s.Engine("q3", weights, threads)
    try:
        for triple, ids in suffixes.items():
            u.require(
                s.literal(engine, answer(triple)) == ids,
                "re-tokenized action path differs",
            )
        for row in rows:
            u.require(
                engine.enc(row["prompt"]) == row["prompt_ids"],
                "different prompt encoding",
            )
        layout = plan(rows, suffixes)
        total = sum(v[2] for v in layout)
        records = []
        done = 0
        print(
            "forks", len(rows) * 7, "batches", len(layout), "nodes", total, flush=True
        )
        for i, batch, nodes, routes in groups(rows, suffixes):
            arrays = s.decode(engine, nodes, routes)
            for row, vals in zip(batch, arrays, strict=True):
                logp = {
                    key: [-vals[j * 2], -vals[j * 2 + 1]]
                    for j, key in enumerate(PRIORS)
                }
                records.append(
                    {
                        "id": row["id"],
                        "prompt_sha256": u.digest(row["prompt"].encode()),
                        "truth": row["truth"],
                        "logp": logp,
                        **probabilities(logp, row["truth"]),
                    }
                )
            done += len(nodes)
            elapsed = time.monotonic() - start
            print(
                "rows",
                i + len(batch),
                "elapsed",
                round(elapsed, 2),
                "projected_seconds",
                round(elapsed * total / done),
                flush=True,
            )
        meta = {
            "version": 1,
            "model": "q3",
            "source_sha256": digest,
            "fixed_sha256": fixed_digest,
            "checkpoint_sha256": u.MODELS["q3"][3],
            "revision": u.MODELS["q3"][1],
            "prior_order": list(PRIORS),
            "choices": ["=A", "=B"],
            "suffixes": suffixes,
            "plan": layout,
            "units": "natural_log_probability",
            "decimals": u.DECIMALS,
            "threads": threads,
            "engine": s.L.__version__,
            "numpy": s.np.__version__,
            "batch": u.BATCH,
            "context": u.CONTEXT,
            "group": GROUP,
        }
    finally:
        engine.close()
    return b"".join(encoded(r) + b"\n" for r in [meta, *records])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("anchors", type=Path)
    parser.add_argument("--fixed", type=Path, default=DEFAULT_FIXED)
    parser.add_argument("--directory", type=Path, default=u.HERE)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    inputs = panel(args.anchors, args.fixed)
    root = args.directory
    private = root / "private"
    archive, export, summary = private / RAW, private / EXPORT, root / RECEIPT
    if args.weights is None:
        raw = gzip.decompress(archive.read_bytes())
        report, payload = verify(raw, *inputs)
        u.require(
            payload == export.read_bytes()
            and report == json.loads(summary.read_bytes()),
            "export mismatch",
        )
    else:
        os.umask(0o077)
        private.mkdir(parents=True, exist_ok=True, mode=0o700)
        ignored = private / ".gitignore"
        if not ignored.exists():
            ignored.write_text("*\n")
        for path in (archive, export, summary):
            if path.exists():
                raise FileExistsError(path)
        raw = run(*inputs, args.weights, args.threads)
        with archive.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
        report, payload = verify(raw, *inputs)
        with export.open("xb") as f:
            f.write(payload)
        with summary.open("x") as f:
            print(json.dumps(report, indent=2, allow_nan=False, sort_keys=True), file=f)
    print("verified", report["rows"], "forks", report["forks"], flush=True)


if __name__ == "__main__":
    main()
