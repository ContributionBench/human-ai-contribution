"""Deterministic input handling, path packing and offline unit-loss replay."""

from __future__ import annotations

import base64
import bisect
import gzip
import hashlib
import json
import math
from collections import Counter
from itertools import accumulate
from pathlib import Path

HERE = Path(__file__).resolve().parent
# One registry for both offline replay and optional local inference.
MODELS = {
    "q25": (
        "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "9217f5db79a29953eb74d5343926648285ec7e67",
        "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
    ),
    "smol": (
        "bartowski/SmolLM2-360M-Instruct-GGUF",
        "7be6f65f1db715fe5dc5a4634c0d459b4eed42ec",
        "SmolLM2-360M-Instruct-Q4_K_M.gguf",
        "2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2",
    ),
    "q3": (
        "unsloth/Qwen3-0.6B-GGUF",
        "50968a4468ef4233ed78cd7c3de230dd1d61a56b",
        "Qwen3-0.6B-Q4_K_M.gguf",
        "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
    ),
}

CONTEXT = 3072
BATCH = 768
MAX_PATHS = 144
DECIMALS = 8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def inputs(path):
    data = Path(path).read_bytes()
    rows = json.loads(data, object_pairs_hook=unique)
    require(isinstance(rows, list) and rows, "nonempty list expected")
    ids = set()
    for item in rows:
        require(
            isinstance(item, dict)
            and set(item) >= {"id", "target", "units", "prefixes"},
            "missing anchor fields",
        )
        key = item["id"]
        require(type(key) in (int, str) and key not in ids, "bad or duplicate id")
        ids.add(key)
        target = item["target"]
        units = item["units"]
        require(
            isinstance(target, str) and target and target.isascii(),
            "nonempty ASCII target expected",
        )
        require(
            isinstance(units, list)
            and all(isinstance(u, str) and u for u in units)
            and "".join(units) == target,
            "unit boundaries",
        )
        variants = item["prefixes"]
        require(isinstance(variants, dict) and variants, "missing variants")
        if isinstance(variants.get("variants"), dict):
            nested = variants.pop("variants")
            require(not set(variants).intersection(nested), "ambiguous variant")
            variants.update(nested)
        require(
            all(
                k
                and isinstance(s, str)
                and "<|im_start|>" not in s
                and "<|im_end|>" not in s
                for k, s in variants.items()
            ),
            "raw user strings expected",
        )
    return digest(data), rows


def prompt(user, model):
    require(model in MODELS, "unknown model")
    return (
        "<|im_start|>user\n"
        + user
        + "<|im_end|>\n<|im_start|>assistant\n"
        + ("<think>\n\n</think>\n\n" if model == "q3" else "")
    )


def align(units, parts):
    """Assign each complete token to the unit containing its final UTF-8 byte."""
    raw = "".join(units).encode("ascii")
    cuts = list(accumulate(len(u.encode("ascii")) for u in units))
    require(cuts and all(u for u in units), "empty unit")
    require(parts and all(parts) and b"".join(parts) == raw, "token reconstruction")
    offsets = []
    assignment = []
    crossing = []
    start = 0
    for i, part in enumerate(parts):
        end = start + len(part)
        offsets.append([start, end])
        unit = bisect.bisect_left(cuts, end)
        assignment.append(unit)
        if unit and start < cuts[unit - 1]:
            crossing.append(i)
        start = end
    counts = Counter(assignment)
    return {
        "byte_offsets": offsets,
        "unit_index": assignment,
        "unit_token_counts": [counts[i] for i in range(len(units))],
        "crossing_tokens": crossing,
    }


def aggregate(losses, assignment, n_units):
    """Sum archived eight-decimal natural units exactly on an integer grid."""
    scale = 10**DECIMALS
    values = [0] * n_units
    for loss, index in zip(losses, assignment, strict=True):
        require(
            type(loss) in (float, int)
            and math.isfinite(loss)
            and loss >= 0
            and loss == round(loss, DECIMALS),
            "invalid NLL",
        )
        require(type(index) is int and 0 <= index < n_units, "invalid unit index")
        values[index] += round(loss * scale)
    return [v / scale for v in values]


def paths_for(records):
    """Deduplicate complete trajectories and group token-identical prefixes."""
    grouped = {}
    for i, r in enumerate(records):
        target = tuple(r["target_ids"])
        for k, prefix in r["prefix_ids"].items():
            path = (tuple(prefix), target)
            grouped.setdefault(path, []).append((i, k))
    paths = sorted(grouped)
    return paths, [grouped[path] for path in paths]


def trie(paths):
    root = {}
    nodes = []
    routes = []
    for sid, (prefix, target) in enumerate(paths):
        require(prefix and target, "empty trajectory")
        branch = root
        route = []
        for pos, token in enumerate((*prefix, *target[:-1])):
            if token not in branch:
                branch[token] = (len(nodes), {})
                nodes.append((token, pos, [], set()))
            idx, branch = branch[token]
            nodes[idx][2].append(sid)
            j = pos - len(prefix) + 1
            if j >= 0:
                y = target[j]
                nodes[idx][3].add(y)
                route.append((idx, y))
        routes.append(route)
    return nodes, routes


def pack(paths, path_limit=MAX_PATHS):
    """Greedily pack up to 144 sequences and 3072 distinct history nodes."""
    require(
        type(path_limit) is int and 1 <= path_limit <= MAX_PATHS, "invalid path cap"
    )
    start = 0
    while start < len(paths):
        end = start
        root = {}
        size = 0
        while end < min(len(paths), start + path_limit):
            prefix, target = paths[end]
            cursor = root
            for t in (*prefix, *target[:-1]):
                if t not in cursor:
                    cursor[t] = {}
                    size += 1
                cursor = cursor[t]
            if size > CONTEXT:
                break
            end += 1
        require(end > start, "single trajectory exceeds context")
        nodes, routes = trie(paths[start:end])
        yield start, end, nodes, routes
        start = end


def plan(paths, path_limit=MAX_PATHS):
    return [
        [i, j, len(nodes), sum(bool(n[3]) for n in nodes)]
        for i, j, nodes, _ in pack(paths, path_limit)
    ]


def account(records, paths):
    return {
        "anchors": len(records),
        "paths": sum(len(r["prefix_ids"]) for r in records),
        "unique_paths": len(paths),
        "positions": sum(len(r["target_ids"]) * len(r["prefix_ids"]) for r in records),
        "unique_path_positions": sum(len(t) for _, t in paths),
        "crossing_tokens_per_anchor_total": sum(
            len(r["crossing_tokens"]) for r in records
        ),
        "unassigned_units_per_anchor_total": sum(
            r["unit_token_counts"].count(0) for r in records
        ),
    }


def check(header, records, source_hash, anchors):
    model = header["model"]
    require(header["version"] == 1 and model in MODELS, "unknown format")
    repo, rev, filename, checkpoint = MODELS[model]
    require(
        (
            header["repository"],
            header["revision"],
            header["filename"],
            header["checkpoint_sha256"],
        )
        == (repo, rev, filename, checkpoint),
        "checkpoint identity",
    )
    require(header["source_sha256"] == source_hash, "input digest")
    require(
        header["loss_decimals"] == DECIMALS
        and header["units"] == "nats"
        and header["assignment"] == "last_byte"
        and header["eog_included"] is False,
        "event metadata",
    )
    require(
        (header["batch"], header["context"], header["max_paths"])
        == (BATCH, CONTEXT, MAX_PATHS),
        "batch metadata",
    )
    require(len(anchors) == len(records), "missing anchors")
    pieces = {
        int(k): base64.b64decode(v, validate=True)
        for k, v in header["piece_base64"].items()
    }

    def parts(ids):
        require(
            ids
            and all(
                type(t) is int and 0 <= t < header["vocab_size"] and pieces.get(t)
                for t in ids
            ),
            "invalid token ID",
        )
        return [pieces[t] for t in ids]

    encoded = {}
    targets = {}
    for item, r in zip(anchors, records, strict=True):
        require(item["id"] == r["id"], "row order")
        raw = item["target"].encode("ascii")
        require(digest(raw) == r["target_sha256"], "target differs")
        alignment = align(item["units"], parts(r["target_ids"]))
        require(all(r[k] == v for k, v in alignment.items()), "alignment")
        require(
            targets.setdefault(raw, r["target_ids"]) == r["target_ids"],
            "duplicate target differs",
        )
        names = set(item["prefixes"])
        require(
            all(set(r[k]) == names for k in ("prefix_ids", "losses", "unit_losses")),
            "arm coverage",
        )
        for k, msg in item["prefixes"].items():
            prompt_bytes = prompt(msg, model).encode()
            ids = r["prefix_ids"][k]
            require(b"".join(parts(ids)) == prompt_bytes, "user prefix")
            require(
                encoded.setdefault(prompt_bytes, ids) == ids, "duplicate prefix differs"
            )
            sums = aggregate(r["losses"][k], r["unit_index"], len(item["units"]))
            require(sums == r["unit_losses"][k], "unit sums")
    paths, refs = paths_for(records)
    require(
        header["plan"] == plan(paths, header.get("path_limit", MAX_PATHS)), "packing"
    )
    require(header["counts"] == account(records, paths), "prediction counts")
    for ref in refs:
        a, b = ref[0]
        require(
            all(records[i]["losses"][k] == records[a]["losses"][b] for i, k in ref),
            "duplicate losses differ",
        )
    return header, records


def read(path, anchors_path):
    raw = gzip.decompress(Path(path).read_bytes())
    header, *records = [
        json.loads(line, object_pairs_hook=unique) for line in raw.splitlines()
    ]
    return check(header, records, *inputs(anchors_path))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("anchors", type=Path)
    parser.add_argument("traces", nargs="+", type=Path)
    options = parser.parse_args()
    for file in options.traces:
        meta, rows = read(file, options.anchors)
        print(
            meta["model"],
            meta["source_sha256"],
            json.dumps(meta["counts"], sort_keys=True),
        )
