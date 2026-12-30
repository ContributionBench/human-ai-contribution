"""Optimizer reservation and interruption tests with a fully local fake client."""

import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import Mock, patch

from contributionbench import decompose, optimize_prompt
from contributionbench.cli import main


class OptimizeFileTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.prompt = self.root / "prompt.md"
        self.tests = self.root / "tests.json"
        self.source = "Private task.\n\nOptional note."
        self.cases = [
            {
                "id": split + "1",
                "split": split,
                "input": "private-" + split,
                "expected": {"answer": "PRIVATE-CORRECT"},
            }
            for split in ("dev", "verify")
        ]
        self.prompt.write_text(self.source, encoding="utf-8")
        self.tests.write_text(json.dumps(self.cases), encoding="utf-8")
        self.trace = self.root / "trace.json"
        self.journal = self.root / "trace.json.partial.jsonl"
        self.paths = {
            "--json": self.root / "report.json",
            "--html": self.root / "report.html",
            "--markdown": self.root / "report.md",
            "--trace": self.trace,
            "--write-prompt": self.root / "cut.md",
        }
        self.client = Mock(provider="openai", effort="none", max_tokens=80)
        self.client.estimate.return_value = 0.0001
        self.client.stats.return_value = {
            "input_tokens": 0,
            "output_tokens": 0,
            "estimated_usd": 0,
        }
        self.good = {"answer": "PRIVATE-CORRECT"}
        self.client.return_value = self.good
        self.patch = patch(
            "contributionbench.optimize_cli.client_for", return_value=self.client
        )
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def invoke(self, *args, status=0, replay=None, preview=False):
        flags = ["optimize", self.prompt, "--tests", self.tests]
        if replay:
            flags.extend(["--observations", replay, "--json", "-"])
        else:
            flags.extend(["--model", "gpt-6-luna", "--budget", "1"])
            if not preview:
                flags.append("--execute")
            for key, path in self.paths.items():
                flags.extend([key, path])
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(list(map(str, [*flags, *args])))
        self.assertEqual(rc, status, err.getvalue())
        if status == 2:
            self.assertEqual(out.getvalue(), "")
        return out.getvalue(), err.getvalue()

    def check_files(self, *kept):
        self.assertEqual(set(self.root.iterdir()), {self.prompt, self.tests, *kept})
        if os.name == "posix":
            for path in kept:
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_private_reservations_exist_before_first_request(self):
        def send(_):
            self.check_files(*self.paths.values(), self.journal)
            for path in self.paths.values():
                self.assertEqual(path.stat().st_size, 0)
            return self.good

        self.client.side_effect = send
        self.invoke("--workers", 2, "--repeats", 2)
        self.assertEqual(self.client.call_count, 8)
        self.check_files(*self.paths.values())
        self.assertEqual(len(json.loads(self.trace.read_text())["rows"]), 8)
        out, _ = self.invoke(replay=self.trace)
        self.assertEqual(json.loads(out)["status"], "verified")
        self.assertEqual(self.client.call_count, 8)

    def test_unwritable_final_destination_stops_before_dispatch(self):
        # An actual OS open can fail after an existence-only check succeeds.
        original = os.open

        def denied(name, *args, **kwargs):
            if Path(name) == self.paths["--write-prompt"]:
                raise PermissionError("test reservation failure")
            return original(name, *args, **kwargs)

        with patch("contributionbench.optimize_files.os.open", side_effect=denied):
            self.invoke(status=2)
        self.client.assert_not_called()
        self.check_files()

    def test_preview_checks_all_outputs_without_leaving_files(self):
        original = os.open
        self.paths["--json"] = Path("-")
        for denied in (*list(self.paths.values())[1:], self.journal):
            def fail_one(name, *args, denied=denied, **kwargs):
                if Path(name) == denied:
                    raise PermissionError("unwritable")
                return original(name, *args, **kwargs)

            with self.subTest(denied=denied), patch(
                "contributionbench.optimize_files.os.open", side_effect=fail_one
            ):
                self.invoke(preview=True, status=2)
                self.check_files()
        out, _ = self.invoke(preview=True)
        self.assertEqual(json.loads(out)["max_requests"], 4)
        self.check_files()
        self.client.assert_not_called()

    def test_preview_keeps_only_requested_json_preview(self):
        self.invoke(preview=True)
        self.check_files(self.paths["--json"])
        self.client.assert_not_called()

    def test_sidecar_collision_does_not_overwrite_or_dispatch(self):
        self.journal.write_text("existing")
        self.invoke(status=2)
        self.client.assert_not_called()
        self.assertEqual(self.journal.read_text(), "existing")
        self.assertEqual(
            set(self.root.iterdir()), {self.tests, self.prompt, self.journal}
        )

    def test_no_data_no_leftovers(self):
        self.client.side_effect = ValueError("Run stopped")
        self.invoke(status=2)
        self.check_files()

    def test_failed_run_leaves_only_numeric_diagnostic_and_refuses_replay(self):
        self.client.side_effect = [
            self.good,
            {"answer": "private-wrong"},
            ValueError("Run stopped"),
        ]
        _, err = self.invoke(status=2)
        self.assertIn("2 completed rows", err)
        self.check_files(self.journal)
        raw = self.journal.read_text(encoding="utf-8")
        header, first, second = map(json.loads, raw.splitlines())
        self.assertEqual(header["schema"], "contributionbench.suite.partial.v1")
        self.assertEqual(
            [first["scores"], second["scores"]], [{"answer": 1}, {"answer": 0}]
        )
        markers = ("PRIVATE-CORRECT", "private-wrong", "private-dev", "Private task")
        for value in markers:
            self.assertNotIn(value, raw + err)
        _, err = self.invoke(replay=self.journal, status=2)
        self.assertIn("cannot be replayed", err)
        self.assertEqual(self.client.call_count, 3)

    def test_in_flight_grades_survive_parallel_failure(self):
        started = Barrier(2, timeout=5)

        def send(text):
            started.wait()
            if "Optional note." in text:
                raise ValueError("Provider stopped")
            return self.good

        self.client.side_effect = send
        self.invoke("--workers", 2, status=2)
        self.check_files(self.journal)
        _, row = map(json.loads, self.journal.read_text().splitlines())
        self.assertEqual(row["mask"], "0")
        self.assertEqual(row["scores"], {"answer": 1})

    def test_failed_checkpoint_before_dispatch_removes_all_reservations(self):
        with patch(
            "contributionbench.optimize_files.os.fsync", side_effect=OSError("full")
        ):
            self.invoke(status=2)
        self.client.assert_not_called()
        self.check_files()

    def test_failed_checkpoint_during_scoring_stops_new_calls(self):
        from contributionbench.optimize_files import _Outputs

        original = _Outputs.record

        def fail_second(files, row):
            if files.completed:
                raise OSError("full")
            original(files, row)

        with patch.object(_Outputs, "record", fail_second):
            self.invoke(status=2)
        self.assertEqual(self.client.call_count, 2)
        self.check_files(self.journal)
        self.assertEqual(len(self.journal.read_text().splitlines()), 2)

    def test_interrupted_predictor_preserves_only_graded_rows(self):
        predict = Mock(side_effect=["PRIVATE-CORRECT", KeyboardInterrupt()])
        with redirect_stderr(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            optimize_prompt(
                decompose(self.source), self.cases, predict, trace_path=self.trace
            )
        self.check_files(self.journal)
        self.assertEqual(len(self.journal.read_text().splitlines()), 2)

    def test_failure_while_rendering_rolls_back_already_written_trace(self):
        with patch(
            "contributionbench.suite_report.render_suite",
            side_effect=OSError("write error"),
        ):
            self.invoke(status=2)
        self.check_files(self.journal)
        self.assertEqual(len(self.journal.read_text().splitlines()), 5)
        # Even a journal with all expected rows lacks a finalized decision.
        self.invoke(replay=self.journal, status=2)

    @unittest.skipUnless(os.name == "posix", "Open-file replacement requires POSIX")
    def test_changed_destination_is_neither_written_nor_removed(self):
        path = self.paths["--json"]

        def replace(_):
            if self.client.call_count == 1:
                path.unlink()
                path.write_text("replacement")
            return self.good

        self.client.side_effect = replace
        self.invoke(status=2)
        self.assertEqual(path.read_text(), "replacement")
        self.assertEqual(
            set(self.root.iterdir()), {self.prompt, self.tests, self.journal, path}
        )

    def test_in_place_edit_to_reservation_preserves_edit_and_journal(self):
        edited = b"x" * 2000

        def write_in_place(_):
            if self.client.call_count == 1:
                self.trace.write_bytes(edited)
            return self.good

        self.client.side_effect = write_in_place
        _, err = self.invoke(status=2)
        self.assertIn("changed during optimization", err)
        self.assertIn("Partial diagnostic", err)
        self.assertEqual(self.trace.read_bytes(), edited)
        self.check_files(self.trace, self.journal)
        self.assertEqual(len(self.journal.read_text().splitlines()), 5)

    def test_same_size_edit_after_write_still_fails(self):
        def edit_trace(_):
            stat = self.trace.stat()
            self.trace.write_bytes(b"x" * stat.st_size)
            os.utime(self.trace, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            return "<html></html>"

        with patch("contributionbench.suite_report.render_suite", edit_trace):
            _, err = self.invoke(status=2)
        self.assertIn("changed during optimization", err)
        self.check_files(self.trace, self.journal)
        self.assertGreater(self.trace.stat().st_size, 0)
        self.assertEqual(set(self.trace.read_bytes()), {ord("x")})

    def test_preview_and_execution_check_rendered_overlap(self):
        self.cases[1]["input"] = "\nOptional note.\nprivate-dev"
        self.tests.write_text(json.dumps(self.cases))
        for preview in (True, False):
            _, err = self.invoke(preview=preview, status=2)
            self.assertIn("identical across splits", err)
            self.check_files()
        self.client.assert_not_called()

    def test_preview_reports_nine_decimal_places(self):
        self.client.estimate.return_value = 0.000000123
        _, err = self.invoke(preview=True)
        self.assertIn("$0.000000492 / $1.000000000", err)
        self.client.assert_not_called()

    def test_rejects_rounded_thresholds_before_any_call(self):
        for flag, value in [
            ("--min-score", "0.50000000000000001"),
            ("--max-drop", "0.49999999999999999"),
        ]:
            _, err = self.invoke(flag, value, status=2)
            self.assertIn("precision", err)
            self.check_files()
        self.client.assert_not_called()

    def test_split_manifest_needs_json_suffix(self):
        for filename, expected in [
            ("blocks.jsonl", 2),
            ("blocks.txt", 2),
            ("blocks", 2),
            ("blocks.JSON", 0),
        ]:
            target = self.root / filename
            with redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                status = main(["split", str(self.prompt), "--json", str(target)])
            self.assertEqual(status, expected)
            self.assertEqual(target.exists(), expected == 0)

    def test_rejected_cut_removes_prompt_reservation(self):
        self.client.return_value = {"answer": "wrong"}
        self.invoke("--require-cut", status=1)
        kept = [v for k, v in self.paths.items() if k != "--write-prompt"]
        self.check_files(*kept)


if __name__ == "__main__":
    unittest.main()
