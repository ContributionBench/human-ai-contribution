"""Permutation diagnostics checked against explicit traversals of each order."""

import contextlib
import io
import json
import math
import random
import statistics
import tempfile
import unittest
from pathlib import Path

from contributionbench import analyze, plan
from contributionbench.cli import main


class SamplingTests(unittest.TestCase):
    def test_complete_sample_uses_symmetry_without_extra_queries(self):
        calls = []

        def all_required(mask):
            calls.append(mask)
            return [mask == "111"]

        result = analyze(
            list("abc"),
            {"decision": 1},
            all_required,
            mode="utility",
            method="sample",
            max_evals=8,
        )
        self.assertEqual(calls, plan(3, method="sample", max_evals=8))
        self.assertEqual(len(set(calls)), len(calls))
        self.assertEqual(result["evaluations"], 8)
        self.assertEqual(result["method"], "exact")
        self.assertEqual(result["requested_method"], "sample")
        self.assertEqual((result["samples"], result["seed"]), (128, 42))
        for row in result["attributions"]:
            self.assertEqual(row["weighted"], 1 / 3)
            self.assertEqual(row["pooled"], 1 / 3)
            self.assertNotIn("permutation_se", row)

    def test_weighted_and_pooled_order_errors_preserve_covariance(self):
        fields = list("abcde")
        samples, seed = 9, 73
        opts = dict(method="sample", samples=samples, seed=seed)

        def effects(mask):
            a, b, c, d, e = map(int, mask)
            v = (a * b + c * d) / 4
            return v, -v, (e * b + a * d) / 2

        for mode in ("utility", "loss"):
            calls = []

            def measure(mask):
                calls.append(mask)
                x, y, z = effects(mask)
                if mode == "utility":
                    return [x, 1 + y, z]
                return [2 * (1 - x), 8 * (1 - y), 10 * (1 - z)]

            def aggregate(mask):
                x, y, z = effects(mask)
                pooled = (
                    (x + y + z) / 3
                    if mode == "utility"
                    else (2 * x + 8 * y + 10 * z) / 20
                )
                return (x + y) / 2, pooled

            result = analyze(
                fields, {"x": 1, "y": 1, "z": 0}, measure, mode=mode, **opts
            )
            self.assertEqual(result["method"], "sample")
            self.assertEqual(calls, plan(len(fields), unit_count=3, **opts))
            self.assertEqual(len(set(calls)), len(calls))
            rng = random.Random(seed)
            changes = {field: [] for field in fields}
            for _ in range(samples):
                mask = ["0"] * len(fields)
                order = fields.copy()
                rng.shuffle(order)
                for field in order:
                    before = aggregate(mask)
                    mask[fields.index(field)] = "1"
                    after = aggregate(mask)
                    changes[field].append([b - a for a, b in zip(before, after)])

            for row in result["attributions"]:
                for col, label in enumerate(("weighted", "pooled")):
                    vals = [v[col] for v in changes[row["field"]]]
                    se = statistics.stdev(vals) / math.sqrt(samples)
                    self.assertAlmostEqual(row[label], statistics.mean(vals))
                    self.assertAlmostEqual(row["permutation_se"][label], se)
                self.assertEqual(row["permutation_se"]["weighted"], 0)
            json.dumps(result, allow_nan=False)

    def test_missing_se_is_distinct_from_measured_zero(self):
        for samples, expected in [(1, None), (3, 0)]:
            result = analyze(
                list("abcde"),
                {"x": 1, "y": 1},
                lambda _: [0, 7],
                method="sample",
                samples=samples,
            )
            for row in result["attributions"]:
                self.assertIsNone(row["weighted"])
                self.assertEqual(
                    row["permutation_se"], {"weighted": None, "pooled": expected}
                )

    def test_cli_replays_with_the_same_orders_and_reports_actual_method(self):
        def run(*args):
            out = io.StringIO()
            with (
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(main([str(arg) for arg in args]), 0)
            return out.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "case.json"
            run("init", case)
            for samples, method in [(2, "sample"), (128, "exact")]:
                opts = ["--method", "sample", "--samples", samples]
                trace = Path(tmp) / f"{samples}.json"
                result = Path(tmp) / f"{method}.json"
                summary = run("demo", *opts, "--trace", trace, "--json", result)
                data = json.loads(result.read_text(encoding="utf-8"))
                self.assertEqual(data["method"], method)
                self.assertIn(
                    "Weighted SE" if method == "sample" else "Using exact", summary
                )
                replay = run("run", case, "--observations", trace, *opts, "--json", "-")
                self.assertEqual(data, json.loads(replay))
