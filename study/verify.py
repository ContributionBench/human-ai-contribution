"""Offline only. Verify aggregate evidence in Git, optionally replay the private responses."""

import argparse
import importlib
import json
import math
import os
import unittest
import zipfile
from pathlib import Path
from statistics import fmean

import bridge
import design
import metrics
import observations as obs

HERE = Path(__file__).resolve().parent
PANELS = {"value": 6144, "repeat": 6144, "label": 12288, "bridge": 3456}
REPORTS = (
    *PANELS,
    "reference",
    "forks",
    "transfer",
    "inputs",
    "layout",
    "format_check",
    "probe_value",
)
REQUIRED = {
    "README.txt",
    "value.jsonl.gz",
    "label.jsonl.gz",
    "repeat.jsonl.gz",
    "writing.jsonl.gz",
    "local/q3_replies.json",
    "local/q3_generated.jsonl.gz",
    "local/q3_forks.jsonl.gz",
    "local/empty.jsonl.gz",
    *(f"traces/{q}.jsonl.gz" for q in ("q3", "q25", "smol", "q3_32")),
}


def compare(x, y, at="report"):
    if isinstance(x, dict):
        obs.valid(isinstance(y, dict) and x.keys() == y.keys(), at + " keys")
        for k, v in x.items():
            compare(v, y[k], at + "." + k)
    elif isinstance(x, list):
        obs.valid(isinstance(y, list) and len(x) == len(y), at + " list")
        for j, (v, w) in enumerate(zip(x, y, strict=True)):
            compare(v, w, at + f"[{j}]")
    elif isinstance(x, float):
        obs.valid(type(y) in (int, float) and abs(x - y) <= 1e-11, at + " changed")
    else:
        obs.valid(type(x) == type(y) and x == y, at + " inconsistent")


def aggregates(results):
    n = 0
    cost = 0
    for key, size in PANELS.items():
        panel = "writing" if key == "bridge" else "value" if key == "repeat" else key
        models, k = obs.FILES[panel]
        usage = results[key]["usage"]
        obs.valid(
            set(usage) == set(models) and k * len(usage) == size, "panel coverage"
        )
        for m, r in usage.items():
            obs.valid(r["rows"] == sum(r["status"].values()) == k, "usage coverage")
            inp, out = obs.RATES[m]
            compare(r["usd"], (r["input"] * inp + r["output"] * out) / 1e6)
            n += k
            cost += r["usd"]
    obs.valid(n == 28032, "total scheduled")
    for g in obs.MODELS:
        obs.valid(results["value"]["outcomes"][g]["counts"]["n"] == 1536, "outcomes")
        x = results["label"]["models"][g]["arms"]
        for m in ("correct", "alignment", "strict_correct", "strict_alignment"):
            compare(
                x["delta_" + m]["mean"],
                x["shared_" + m]["mean"] - x["disjoint_" + m]["mean"],
            )
        for a, b in (("high", "low"), ("low", "high")):
            compare(
                x["delta_free_" + a]["mean"],
                x["shared_free_" + a]["mean"] - x["disjoint_free_" + b]["mean"],
            )
    for m in ("q3", "q25", "smol"):
        ev = results["value"]["evaluators"][m]
        obs.valid(
            ev["primary_count_including_roles"] == 55296
            and ev["predictions_per_method"] == 13824,
            "comparisons",
        )
        q = ev["utility"]["primary"]
        obs.valid(
            set(q) == set(metrics.METHODS) and q["count"] == q["tie"] == 0.5, "methods"
        )
        compare(q, results["repeat"]["evaluators"][m]["first"]["utility"])
        compare(q["graded_htr"], ev["roles"]["utility"])
        compare(q["graded_htr"], ev["htr"]["mean"])
        r = results["reference"][m]["utility"]
        compare(r["task_graded_htr"], q["graded_htr"])
        compare(r["task_raw_full"], q["raw_full"])
        compare(r["zero_task_raw_full"], r["zero_empty_raw_full"])
        for method, v in q.items():
            obs.valid(0 <= v <= 1 and math.isfinite(v), "score")
            for group in ("by_family", "by_writer"):
                compare(v, fmean(s[method] for s in ev[group].values()))
            for right, left in (("same_receipt", "mixed_receipt"), ("one", "two")):
                compare(
                    v, (ev["utility"][right][method] + ev["utility"][left][method]) / 2
                )
            if method != "graded_htr":
                compare(ev["htr_minus"][method]["mean"], q["graded_htr"] - v)
        compare(ev["zero_margin"]["raw_full"], r["zero_empty_raw_full"])
    q = results["value"]["evaluators"]["q3"]["utility"]["primary"]
    for k in ("graded_htr", "raw_full", "solver_prior"):
        compare(q[k], results["forks"]["hosted"]["primary"][k])
    for m, x in results["layout"]["first"].items():
        compare(x, q[m])
    for m, x in results["layout"]["directions"].items():
        obs.valid(
            x["unchanged"] + x["one_tie"] + x["reversed"] == 13824 == x["total"],
            "direction counts",
        )
    reps = results["repeat"]["evaluators"]["q3"]
    probe = results["probe_value"]["overall"]["weighted"]
    compare(probe["full"], reps["other_draw"]["mean"])
    compare(probe["solver_prior"], reps["second"]["utility"]["solver_prior"])
    compare(probe["solver_prior"], results["transfer"]["overall"]["primary"]["solver"])
    for m in obs.MODELS:
        compare(
            results["label"]["models"][m]["arms"]["delta_alignment"]["mean"],
            results["format_check"]["models"][m]["directed"]["main"]["delta_alignment"][
                "mean"
            ],
        )
    obs.valid(len(bridge.schedule()) == 1728 and len(design.cases()) == 96, "schedule")
    print(
        f"Verified 96 cases and 12 writing dossiers. {n:,} saved hosted records. Estimated standard cost USD {cost:.6f}."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        help="External private evidence ZIP. No extraction required.",
    )
    args = parser.parse_args()
    os.environ.pop("EXECUTABLE_ARCHIVE", None)
    if args.archive:
        os.environ["EXECUTABLE_ARCHIVE"] = str(args.archive.resolve(strict=True))
        with zipfile.ZipFile(args.archive) as z:
            obs.valid(sorted(z.namelist()) == sorted(REQUIRED), "archive members")
        for name in REQUIRED:
            obs.read_member(name)
    files = json.loads((HERE / "aggregate_manifest.json").read_bytes())
    expect = {
        "manifest.json",
        "q3_greedy_receipt.json",
        "q3_fork_receipt.json",
        "q3_layout.json",
        "empty_receipt.json",
        *(f"results/{x}.json" for x in REPORTS),
    }
    obs.valid(set(files) == expect, "aggregate index")
    for name, sha in files.items():
        obs.valid(obs.sha((HERE / name).read_bytes()) == sha, "modified " + name)
    obs.valid(
        set(json.loads((HERE / "manifest.json").read_bytes())) == REQUIRED,
        "archive index",
    )
    results = {
        x: json.loads((HERE / "results" / (x + ".json")).read_bytes()) for x in REPORTS
    }
    aggregates(results)
    suite = unittest.defaultTestLoader.discover(str(HERE), pattern="test_*.py")
    run = unittest.TextTestRunner(verbosity=1).run(suite)
    obs.valid(
        run.wasSuccessful() and (not args.archive or not run.skipped), "test failures"
    )
    if args.archive:
        for name in REPORTS:
            rebuilt = importlib.import_module(name).replay()
            compare(results[name], json.loads(obs.encode(rebuilt)), name)
            print("Replayed", name, flush=True)
    else:
        print(
            "Aggregate verification only. Provide --archive to replay the observations."
        )


if __name__ == "__main__":
    main()
