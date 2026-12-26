"""Offline only. All generated text and token observations stay outside the checkout."""

import gzip
import hashlib
import json
import math
import os
import random
import re
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
RATES = {"M": (0.75, 4.5), "L": (0.1, 0.5), "T": (1, 5), "S": (2, 10)}
MODELS = {
    "M": "gpt-5.4-mini-2026-03-17",
    "L": "gpt-6-luna",
    "T": "gpt-6.1-terra",
    "S": "gpt-6.2-sol",
}
FILES = {"value": ("MLTS", 1536), "label": ("MLTS", 3072), "writing": ("LT", 1728)}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def encode(o):
    return json.dumps(
        o, sort_keys=True, ensure_ascii=True, separators=(",", ":")
    ).encode()


def valid(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_member(name):
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    with zipfile.ZipFile(Path(os.environ["EXECUTABLE_ARCHIVE"])) as z:
        valid(
            z.namelist().count(name) == 1 and z.getinfo(name).file_size < 32 * 2**20,
            "missing or duplicated member",
        )
        data = z.read(name)
    valid(sha(data) == manifest[name], "file hash")
    return data


def align(panel, scheduled, rows):
    models, n = FILES[panel]
    expected = {k: sha(t.encode()) for tag, k, t in scheduled if tag == panel}
    valid(len(expected) == n, "schedule")
    result = {m: {} for m in models}
    for m, i, d, model, status, end, inp, out, txt in rows:
        valid(
            m in result and i not in result[m] and i in expected and d == expected[i],
            "response alignment",
        )
        valid(
            model == MODELS[m]
            and status in ("completed", "incomplete")
            and isinstance(txt, str),
            "model/state",
        )
        valid(
            end
            in ("stop", "length", "refusal", "content_filter", "incomplete", "empty")
            and (end != "stop" or (status == "completed" and txt.strip())),
            "finish",
        )
        cap = 320 if panel == "writing" else 256 if m == "S" else 80
        valid(
            type(inp) == type(out) == int and 0 < inp <= 1300 and 0 <= out <= cap,
            "usage",
        )
        result[m][i] = {"text": txt, "end": end, "input": inp, "output": out}
    valid(all(set(row) == set(expected) for row in result.values()), "coverage")
    return result


def panel_data(panel, scheduled):
    raw = gzip.decompress(read_member(panel + ".jsonl.gz"))
    return align(panel, scheduled, map(json.loads, raw.splitlines()))


def usage(data):
    out = {}
    for m, panel in data.items():
        i = sum(x["input"] for x in panel.values())
        o = sum(x["output"] for x in panel.values())
        a, b = RATES[m]
        out[m] = {
            "rows": len(panel),
            "input": i,
            "output": o,
            "usd": round((a * i + b * o) / 1e6, 9),
            "status": dict(Counter(x["end"] for x in panel.values())),
        }
    return out


def blocks(names):
    group = defaultdict(list)
    for k in names:
        group[k.split("-")[0]].append(k)
    return group


@lru_cache(None)
def resamples(keys):
    rng = random.Random(960612)
    ix = {k: i for i, k in enumerate(keys)}
    groups = [[ix[k] for k in group] for group in blocks(keys).values()]
    return tuple(
        [j for g in groups for j in rng.choices(g, k=len(g))] for _ in range(5000)
    )


def describe(values, bootstrap=True):
    if not values or not all(math.isfinite(v) for v in values.values()):
        raise ValueError("empty or nonfinite values")
    names = tuple(sorted(values))
    a = [values[k] for k in names]
    family = blocks(names)
    means = {f: fmean(values[k] for k in g) for f, g in family.items()}
    omit = (
        [fmean(v for k, v in values.items() if k not in g) for g in family.values()]
        if len(family) > 1
        else [fmean(a)]
    )
    out = {
        "mean": fmean(a),
        "clusters": len(values),
        "family": means,
        "omit_family": [min(omit), max(omit)],
        "positive": sum(x > 1e-12 for x in a),
        "negative": sum(x < -1e-12 for x in a),
    }
    if bootstrap:
        v = sorted(sum(a[i] for i in sample) / len(a) for sample in resamples(names))
        out["bootstrap95"] = [v[124], v[4874]]
    return out


def dump(d):
    print(json.dumps(d, sort_keys=True, indent=2, allow_nan=False))


def action_bits(row):
    """First three decisions scored independently. Only unambiguous whole-line assignments count."""
    if row["end"] in ("refusal", "content_filter"):
        return (None,) * 3
    out = []
    for i in "123":
        lines = [
            s.strip()
            for s in row["text"].splitlines()
            if re.match(r"^\s*" + i + r"\s*[:=]", s)
        ]
        match = (
            re.fullmatch(i + r"\s*=\s*([AB])", lines[0]) if len(lines) == 1 else None
        )
        out.append("AB".index(match[1]) if match else None)
    return tuple(out)


def valid_ticket(row):
    if row["end"] != "stop":
        return None
    match = re.fullmatch(r"1=[AB]\n2=[AB]\n3=[AB]\nreceipt=([0-9]{8})", row["text"])
    return match[1] if match else None


def name_choice(row, names):
    valid(len(names) == len(set(names)) == 2, "names")
    if row["end"] != "stop":
        return None
    words = set(re.findall(r"[a-z]+", row["text"].lower()))
    match = [i for i, n in enumerate(names) if n in words]
    return match[0] if len(match) == 1 else None
