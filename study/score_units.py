"""Offline GGUF scoring. One-turn prefixes, exact target paths and byte-aligned units."""

from __future__ import annotations

import argparse
import base64
import ctypes
import gzip
import json
import math
import time
from pathlib import Path

import llama_cpp as L
import numpy as np

import unit_archive as u
from local_engine import Engine


def literal(engine, target):
    raw = target.encode("ascii")
    buf = (ctypes.c_int32 * (len(raw) + 1))()
    n = L.llama_tokenize(engine.vocab, raw, len(raw), buf, len(buf), False, False)
    u.require(
        n > 0 and all(not L.llama_vocab_is_eog(engine.vocab, t) for t in buf[:n]),
        "target tokenization",
    )
    return buf[:n]


def piece(engine, token):
    buf = ctypes.create_string_buffer(32768)
    n = L.llama_token_to_piece(engine.vocab, token, buf, len(buf), 0, True)
    u.require(0 < n <= len(buf), "invalid token bytes")
    return buf.raw[:n]


def prepare(engine, anchors):
    pieces = {}
    prefixes = {}
    targets = {}
    records = []

    def parts(ids):
        for t in ids:
            if t not in pieces:
                pieces[t] = piece(engine, t)
        return [pieces[t] for t in ids]

    for item in anchors:
        target = item["target"]
        if target not in targets:
            targets[target] = literal(engine, target)
        tokens = targets[target]
        variants = {}
        for k, user in item["prefixes"].items():
            message = u.prompt(user, engine.model)
            if message not in prefixes:
                ids = engine.enc(message)
                u.require(
                    b"".join(parts(ids)) == message.encode(),
                    "prefix tokenization changed bytes",
                )
                prefixes[message] = ids
            variants[k] = prefixes[message]
        records.append(
            {
                "id": item["id"],
                "target_ids": tokens,
                "target_sha256": u.digest(target.encode()),
                "prefix_ids": variants,
                "losses": {},
                "unit_losses": {},
                **u.align(item["units"], parts(tokens)),
            }
        )
    return records, pieces


def decode(engine, nodes, routes, audit=None):
    L.llama_memory_clear(L.llama_get_memory(engine.ctx), True)
    batch = engine.b
    values = {}
    for start in range(0, len(nodes), u.BATCH):
        chunk = nodes[start : start + u.BATCH]
        batch.n_tokens = len(chunk)
        for i, (token, pos, sids, targets) in enumerate(chunk):
            batch.token[i] = token
            batch.pos[i] = pos
            batch.n_seq_id[i] = len(sids)
            for j, sid in enumerate(sids):
                batch.seq_id[i][j] = sid
            batch.logits[i] = int(bool(targets))
        status = L.llama_decode(engine.ctx, batch)
        if status:
            raise RuntimeError(f"decode failed {status}")
        pointers = []
        for i, (_, _, _, targets) in enumerate(chunk):
            if not targets:
                continue
            z = np.ctypeslib.as_array(
                L.llama_get_logits_ith(engine.ctx, i), shape=(engine.nv,)
            )
            if audit is not None:
                pointers.append(z.ctypes.data)
            maximum = float(z.max())
            normalizer = math.log(np.exp(z - maximum).sum(dtype=np.float64))
            for t in targets:
                value = (maximum - float(z[t])) + normalizer
                u.require(math.isfinite(value) and value >= 0, "invalid NLL")
                values[start + i, t] = round(value, u.DECIMALS)
        # After calculating all losses for this chunk, independently check the
        # sparse accessors against the contiguous rows of the same CPU buffer.
        if audit is not None and pointers:
            base = ctypes.addressof(L.llama_get_logits(engine.ctx).contents)
            stride = engine.nv * ctypes.sizeof(ctypes.c_float)
            audit["checked"] += len(pointers)
            audit["mismatched"] += sum(
                ptr != base + j * stride for j, ptr in enumerate(pointers)
            )
    return [[values[item] for item in route] for route in routes]


def run(anchors_path, model, weights, out, threads, path_limit=u.MAX_PATHS):
    if out.exists():
        raise FileExistsError(out)
    t0 = time.monotonic()
    digest, anchors = u.inputs(anchors_path)
    net = Engine(model, weights, threads)
    try:
        records, pieces = prepare(net, anchors)
        paths, refs = u.paths_for(records)
        plan = u.plan(paths, path_limit)
        counts = u.account(records, paths)
        total = sum(a[2] for a in plan)
        done = 0
        print(model, digest, counts, "batches", len(plan), "nodes", total, flush=True)
        audit = {"checked": 0, "mismatched": 0} if path_limit != u.MAX_PATHS else None
        for i, j, nodes, routes in u.pack(paths, path_limit):
            results = decode(net, nodes, routes, audit)
            for handles, losses in zip(refs[i:j], results, strict=True):
                for index, name in handles:
                    record = records[index]
                    record["losses"][name] = losses
                    record["unit_losses"][name] = u.aggregate(
                        losses, record["unit_index"], len(record["unit_token_counts"])
                    )
            done += len(nodes)
            elapsed = time.monotonic() - t0
            print(
                model,
                "paths",
                j,
                "nodes",
                done,
                "elapsed",
                round(elapsed, 2),
                "projected_seconds",
                round(elapsed * total / done),
                flush=True,
            )
        repo, rev, fn, checkpoint = u.MODELS[model]
        meta = {
            "version": 1,
            "model": model,
            "repository": repo,
            "revision": rev,
            "filename": fn,
            "checkpoint_sha256": checkpoint,
            "source_sha256": digest,
            "engine": L.__version__,
            "numpy": np.__version__,
            "threads": threads,
            "vocab_size": net.nv,
            "batch": u.BATCH,
            "context": u.CONTEXT,
            "max_paths": u.MAX_PATHS,
            "units": "nats",
            "assignment": "last_byte",
            "loss_decimals": u.DECIMALS,
            "eog_included": False,
            "counts": counts,
            "plan": plan,
            "piece_base64": {
                str(t): base64.b64encode(v).decode() for t, v in sorted(pieces.items())
            },
        }
        if path_limit != u.MAX_PATHS:
            meta["path_limit"] = path_limit
            meta["logit_row_audit"] = audit
        u.check(meta, records, digest, anchors)
        raw = b"".join(
            json.dumps(r, separators=(",", ":"), allow_nan=False).encode() + b"\n"
            for r in [meta, *records]
        )
        out.parent.mkdir(exist_ok=True, parents=True)
        with out.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0))
        print(
            model,
            "archive",
            u.digest(raw),
            "seconds",
            round(time.monotonic() - t0, 2),
            flush=True,
        )
    finally:
        net.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("anchors", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("model", choices=tuple(u.MODELS))
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--path-limit", type=int, default=u.MAX_PATHS)
    args = parser.parse_args()
    out = args.out or u.HERE / "traces" / (args.model + ".jsonl.gz")
    run(args.anchors, args.model, args.weights, out, args.threads, args.path_limit)
