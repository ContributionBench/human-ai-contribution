"""End-to-end offline optimization against the packaged routing observations."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from contributionbench.cli import main

# Number of correct held-out answers over two runs on 12 tickets per model.
PASSES = {
    "gpt-6-luna": 11,
    "gpt-6.1-terra": 10,
    "gpt-6.2-sol": 12,
    "gpt-6.3-astra": 10,
}


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


class OptimizeReplayTests(unittest.TestCase):
    def setUp(self):
        guard = patch(
            "contributionbench.optimize_cli.client_for",
            side_effect=AssertionError("Expected local replay"),
        )
        guard.start()
        self.addCleanup(guard.stop)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "project"
        self.invoke("lab", "--init", self.folder)
        self.blocks = self.folder / "blocks.json"
        self.cases = self.folder / "cases.jsonl"
        self.source = self.folder / "gpt-6.3-astra.json"
        self.cut = self.folder / "shorter.txt"

    def invoke(self, *args, status=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main([str(x) for x in args])
        self.assertEqual(code, status, err.getvalue())
        return out.getvalue(), err.getvalue()

    def replay(self, *args, source=None, status=0):
        return self.invoke(
            "optimize",
            self.blocks,
            "--tests",
            self.cases,
            "--observations",
            source or self.source,
            *args,
            status=status,
        )

    def test_init_and_four_model_results(self):
        self.assertTrue((self.folder / "README.md").is_file())
        self.assertEqual({p.stem for p in self.folder.glob("gpt-*.json")}, set(PASSES))
        cases = [
            json.loads(line)
            for line in self.cases.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(cases), 20)
        for model, passes in PASSES.items():
            with self.subTest(model=model):
                source = self.folder / (model + ".json")
                self.assertEqual(len(_load(source)["rows"]), 160)
                out, err = self.replay(
                    "--json",
                    "-",
                    "--check",
                    "--workers",
                    2,
                    "--write-prompt",
                    self.cut,
                    source=source,
                    status=1,
                )
                result = json.loads(out)
                self.assertEqual(result["model"], model)
                self.assertEqual(result["status"], "rejected")
                self.assertEqual(result["mask"], "01")
                self.assertEqual(result["drop"], ["rule"])
                self.assertEqual(result["keep"], ["example"])
                self.assertEqual(result["locked"], ["task"])
                self.assertEqual(result["repeats"], 2)
                self.assertEqual(result["evaluations"], 112)
                self.assertEqual(result["dev"]["case_count"], 8)
                self.assertEqual(result["verify"]["case_count"], 12)
                self.assertEqual(result["dev"]["score"], 1)
                self.assertEqual(result["verify"]["full_score"], 1)
                self.assertEqual(result["verify"]["score"], passes / 24)
                self.assertEqual(
                    len(result["verify"]["protected_failures"]), 24 - passes
                )
                self.assertFalse(self.cut.exists())
                for case in cases:
                    self.assertNotIn(case["input"], out + err)
                    self.assertNotIn(case["expected"]["route"], out + err)

    def test_replay_writes_only_used_observations_and_round_trips(self):
        trace = self.folder / "subset.json"
        report = self.folder / "result.json"
        review = self.folder / "review.md"
        out, _ = self.replay("--trace", trace, "--json", report, "--markdown", review)
        self.assertEqual(review.read_text(encoding="utf-8").strip(), out.strip())
        self.assertIn("REJECTED", out)
        cached = _load(trace)
        self.assertEqual(len(cached["rows"]), 112)
        self.assertEqual(cached["fingerprint"], _load(self.source)["fingerprint"])
        split = {
            row["id"]: row["split"]
            for row in map(
                json.loads, self.cases.read_text(encoding="utf-8").splitlines()
            )
        }
        for row in cached["rows"]:
            self.assertEqual(set(row), {"id", "mask", "repeat", "scores"})
            self.assertEqual(set(row["scores"]), {"route"})
            if split[row["id"]] == "verify":
                self.assertIn(row["mask"], ["11", "01"])
        restored, _ = self.replay("--json", "-", source=trace)
        self.assertEqual(json.loads(restored), _load(report))

    def test_verified_custom_trace_saves_only_selected_source(self):
        data = _load(self.source)
        data["model"] = "custom"
        for row in data["rows"]:
            row["scores"] = {"route": row["mask"][0] == "1"}
        self.source.write_text(json.dumps(data), encoding="utf-8")
        out, _ = self.replay(
            "--json",
            "-",
            "--check",
            "--write-prompt",
            self.cut,
        )
        result = json.loads(out)
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["mask"], "10")
        self.assertEqual(result["evaluations"], 112)
        self.assertTrue(result["complete"])
        kept = "".join(
            b["text"] for b in _load(self.blocks)["blocks"] if b["id"] != "example"
        )
        self.assertEqual(self.cut.read_bytes(), kept.encode())

    def test_unchanged_does_not_export_a_prompt(self):
        data = _load(self.source)
        for row in data["rows"]:
            row["scores"]["route"] = int(row["mask"] == "11")
        self.source.write_text(json.dumps(data), encoding="utf-8")
        out, _ = self.replay("--json", "-", "--check", "--write-prompt", self.cut)
        result = json.loads(out)
        self.assertEqual(result["status"], "unchanged")
        self.assertEqual(result["evaluations"], 88)
        self.assertFalse(self.cut.exists())

    def test_preserves_existing_files_and_refuses_duplicate_destinations(self):
        previous = self.source.read_bytes()
        self.invoke("lab", "--init", self.folder, status=2)
        for switch in ("--json", "--trace", "--markdown", "--write-prompt"):
            self.replay(switch, self.source, status=2)
        self.replay("--json", self.cut, "--trace", self.cut, status=2)
        self.assertFalse(self.cut.exists())
        self.assertEqual(self.source.read_bytes(), previous)

    def test_trace_fingerprint_covers_template_and_expected_answers(self):
        original = self.blocks.read_bytes()
        blocks = _load(self.blocks)
        blocks["blocks"][-1]["text"] += " private-test-marker"
        self.blocks.write_text(json.dumps(blocks), encoding="utf-8")
        out, err = self.replay(status=2)
        self.assertNotIn("private-test-marker", out + err)
        self.blocks.write_bytes(original)
        lines = self.cases.read_text(encoding="utf-8").splitlines()
        case = json.loads(lines[-1])
        case["expected"]["route"] = "private-test-marker"
        lines[-1] = json.dumps(case)
        self.cases.write_text("\n".join(lines), encoding="utf-8")
        out, err = self.replay(status=2)
        self.assertNotIn("private-test-marker", out + err)

    def test_rejects_invalid_trace_headers_rows_and_missing_heldout_scores(self):
        data = _load(self.source)
        last = next(r for r in data["rows"] if r["mask"] == "01" and r["id"] == "a18")
        variants = [
            {"schema": "unknown"},
            {"comment": "private-test-marker"},
            {"model": "unrecognized"},
            {"fingerprint": "invalid"},
            {"max_masks": True},
            {"repeats": False},
            {"rows": []},
            {"rows": data["rows"] + [last]},
            {"rows": [r for r in data["rows"] if r != last]},
        ]
        for change in [
            {"mask": "1"},
            {"mask": "1x"},
            {"mask": 1},
            {"id": "unknown"},
            {"repeat": 0},
            {"repeat": True},
            {"repeat": 3},
            {"scores": None},
            {"scores": {}},
            {"scores": {"other": 1}},
            {"answer": "private-test-marker"},
            *[{"scores": {"route": value}} for value in [None, -1, 2, 0.5, "1", []]],
        ]:
            rows = deepcopy(data["rows"])
            rows[-1].update(change)
            variants.append({"rows": rows})
        for index, variant in enumerate(variants):
            with self.subTest(index=index):
                self.source.write_text(
                    json.dumps({**data, **variant}), encoding="utf-8"
                )
                out, err = self.replay("--json", self.cut, status=2)
                self.assertNotIn("private-test-marker", out + err)
                self.assertFalse(self.cut.exists())
        for bad_json in [
            '{"model":"custom",' + json.dumps(data)[1:],
            json.dumps(data).replace('"repeat": 1', '"repeat": NaN', 1),
        ]:
            self.source.write_text(bad_json, encoding="utf-8")
            self.replay(status=2)

    def test_smaller_replay_cannot_hide_incomplete_or_inconsistent_saved_plan(self):
        data = _load(self.source)
        verify = {
            c["id"]
            for c in map(
                json.loads, self.cases.read_text(encoding="utf-8").splitlines()
            )
            if c["split"] == "verify"
        }
        rows = data["rows"]
        for change in [
            {"max_masks": 1},
            {"max_masks": 3},
            {"max_masks": 65537},
            {"repeats": 65537},
            {"rows": [r for r in rows if r["mask"] != "00"]},
            {"rows": [r for r in rows if r["repeat"] != 2]},
            {"rows": [r for r in rows if r["id"] not in verify or r["mask"] != "11"]},
            {"rows": [r for r in rows if r["id"] not in verify or r["mask"] != "01"]},
        ]:
            self.source.write_text(json.dumps({**data, **change}), encoding="utf-8")
            self.replay("--repeats", 1, "--max-masks", 3, status=2)
        # A real three-mask design includes all singles but omits the joint cut.
        data.update(max_masks=3, rows=[r for r in rows if r["mask"] != "00"])
        self.source.write_text(json.dumps(data), encoding="utf-8")
        out, _ = self.replay("--json", "-")
        self.assertEqual(json.loads(out)["tested"], 3)

    def test_cannot_discard_recorded_repeats_or_masks(self):
        for flags in [("--repeats", 1), ("--max-masks", 3)]:
            self.replay("--check", "--write-prompt", self.cut, *flags, status=2)
            self.assertFalse(self.cut.exists())

    def test_refuses_incompatible_replay_settings(self):
        for flags in [
            ["--execute"],
            ["--budget", 1],
            ["--effort", "low"],
            ["--max-tokens", 64],
            ["--max-drop", "nan"],
            ["--max-drop", 2],
            ["--repeats", 3],
            ["--workers", 0],
            ["--max-masks", 2],
        ]:
            with self.subTest(flags=flags):
                self.replay(*flags, status=2)
