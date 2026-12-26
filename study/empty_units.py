"""Teacher-forced baseline under an empty ChatML user message, no new responses."""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import math
import os
import time
from pathlib import Path

import unit_archive as u
from greedy_units import encoded

MODELS = ("q3", "q25", "smol")
RAW = "empty.jsonl.gz"
RECEIPT = "empty_receipt.json"


def load_fixed(anchors_path, folder):
    return {m: u.read(Path(folder) / (m + ".jsonl.gz"), anchors_path) for m in MODELS}


def identity(header, records):
    return u.digest(b"".join(encoded(v) + b"\n" for v in [header, *records]))


def group(records, ids):
    paths = [(ids, r["target_ids"]) for r in records]
    nodes, routes = u.trie(paths)
    u.require(
        len(paths) <= u.MAX_PATHS and len(nodes) <= u.CONTEXT, "empty context overflow"
    )
    return nodes, routes


def verify(raw, anchors_path, fixed):
    """Accept decompressed JSONL bytes and {model: (fixed_header, records)}."""
    digest, anchors = u.inputs(anchors_path)
    h, *items = [json.loads(x, object_pairs_hook=u.unique) for x in raw.splitlines()]
    u.require(
        h["version"] == 1
        and h["source_sha256"] == digest
        and h["units"] == "nats"
        and h["assignment"] == "last_byte"
        and h["eog_included"] is False,
        "source or event",
    )
    u.require(
        set(h["models"]) == set(MODELS) and len(items) == len(MODELS) * len(anchors),
        "missing data",
    )
    receipt = {"source_sha256": digest, "archive_sha256": u.digest(raw), "models": {}}
    out = {}
    for i, m in enumerate(MODELS):
        base, records = fixed[m]
        u.check(base, records, digest, anchors)
        info = h["models"][m]
        u.require(
            m == base["model"]
            and info["checkpoint_sha256"] == base["checkpoint_sha256"]
            and info["revision"] == base["revision"],
            "checkpoint",
        )
        u.require(info["fixed_sha256"] == identity(base, records), "fixed digest")
        ids = info["prefix_ids"]
        pieces = [
            base64.b64decode(info["prefix_pieces"][str(t)], validate=True) for t in ids
        ]
        u.require(
            all(type(t) is int and 0 <= t < base["vocab_size"] for t in ids),
            "prefix IDs",
        )
        u.require(b"".join(pieces) == u.prompt("", m).encode(), "not an empty message")
        for t, part in zip(ids, pieces, strict=True):
            if str(t) in base["piece_base64"]:
                u.require(
                    part == base64.b64decode(base["piece_base64"][str(t)]),
                    "prefix bytes",
                )
        nodes, _ = group(records, ids)
        u.require(len(nodes) == info["nodes"], "trie layout")
        out[m] = {}
        section = items[i * len(anchors) : (i + 1) * len(anchors)]
        for record, item in zip(records, section, strict=True):
            u.require(
                item["model"] == m
                and item["id"] == record["id"]
                and item["target_ids"] == record["target_ids"],
                "target alignment",
            )
            sums = u.aggregate(
                item["losses"], record["unit_index"], len(record["unit_token_counts"])
            )
            u.require(sums == item["unit_losses"], "unit loss mismatch")
            out[m][item["id"]] = sums
        receipt["models"][m] = {
            k: v for k, v in info.items() if k not in ("prefix_ids", "prefix_pieces", "cpu")
        }
        receipt["models"][m].update(
            anchors=len(section),
            positions=sum(len(v["losses"]) for v in section),
            mean_unit_nats=[
                math.fsum(x) / len(section) for x in zip(*out[m].values(), strict=True)
            ],
        )
    return receipt, out


def run(anchors_path, fixed, weights, threads):
    import score_units as s

    started = time.monotonic()
    digest, anchors = u.inputs(anchors_path)
    h = {
        "version": 1,
        "source_sha256": digest,
        "units": "nats",
        "assignment": "last_byte",
        "eog_included": False,
        "models": {},
    }
    items = []
    for m in MODELS:
        base, records = fixed[m]
        net = s.Engine(m, weights, threads)
        try:
            prefix = u.prompt("", m)
            ids = net.enc(prefix)
            pieces = {
                str(t): base64.b64encode(s.piece(net, t)).decode() for t in set(ids)
            }
            for item, record in zip(anchors, records, strict=True):
                u.require(
                    s.literal(net, item["target"]) == record["target_ids"],
                    "different target encoding",
                )
            nodes, routes = group(records, ids)
            values = s.decode(net, nodes, routes)
            for record, losses in zip(records, values, strict=True):
                items.append(
                    {
                        "model": m,
                        "id": record["id"],
                        "target_ids": record["target_ids"],
                        "losses": losses,
                        "unit_losses": u.aggregate(
                            losses,
                            record["unit_index"],
                            len(record["unit_token_counts"]),
                        ),
                    }
                )
            h["models"][m] = {
                "checkpoint_sha256": u.MODELS[m][3],
                "revision": u.MODELS[m][1],
                "fixed_sha256": identity(base, records),
                "threads": threads,
                "engine": s.L.__version__,
                "numpy": s.np.__version__,
                "prefix_ids": ids,
                "prefix_pieces": pieces,
                "nodes": len(nodes),
                "prefix_sha256": u.digest(prefix.encode()),
            }
            print(
                m,
                len(nodes),
                "nodes",
                sum(map(len, values)),
                "positions",
                "seconds",
                round(time.monotonic() - started, 2),
                flush=True,
            )
        finally:
            net.close()
    return b"".join(encoded(r) + b"\n" for r in [h, *items])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("anchors", type=Path)
    parser.add_argument("--fixed-dir", type=Path, default=u.HERE / "traces")
    parser.add_argument("--directory", type=Path, default=u.HERE)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    fixed = load_fixed(args.anchors, args.fixed_dir)
    private = args.directory / "private"
    archive = private / RAW
    summary = args.directory / RECEIPT
    if args.weights is None:
        raw = gzip.decompress(archive.read_bytes())
        receipt, _ = verify(raw, args.anchors, fixed)
        u.require(receipt == json.loads(summary.read_bytes()), "empty receipt")
    else:
        os.umask(0o077)
        private.mkdir(parents=True, exist_ok=True, mode=0o700)
        ignored = private / ".gitignore"
        if not ignored.exists():
            ignored.write_text("*\n")
        for path in (archive, summary):
            if path.exists():
                raise FileExistsError(path)
        raw = run(args.anchors, fixed, args.weights, args.threads)
        with archive.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
        receipt, _ = verify(raw, args.anchors, fixed)
        with summary.open("x") as f:
            print(
                json.dumps(receipt, indent=2, allow_nan=False, sort_keys=True), file=f
            )
    print("verified", len(receipt["models"]), "models", flush=True)


if __name__ == "__main__":
    main()
