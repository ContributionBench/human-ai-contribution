"""Collect only simulated responses. Exercise the frozen schedule and real adapters."""

import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from examples.updates import collect, design, transfer

KEY = "mock-credential"


def response(model, text):
    first = {
        "token": "V",
        "logprob": -0.4,
        "top_logprobs": [
            {"token": "V", "logprob": -0.4},
            {"token": "K", "logprob": -2},
            {"token": "hidden-token", "logprob": -5},
        ],
    }
    block = {"type": "output_text", "text": text, "logprobs": [first]}
    return json.dumps(
        {
            "model": model,
            "service_tier": "default",
            "status": "completed",
            "usage": {"input_tokens": 24, "output_tokens": 5},
            "output": [{"type": "message", "status": "completed", "content": [block]}],
        }
    ).encode()


class CollectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = design.schedule()

    def setUp(self):
        env = patch.dict(os.environ, {"OPENAI_API_KEY": KEY}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        network = patch("contributionbench.hosted.build_opener")
        self.open = network.start().return_value.open
        self.addCleanup(network.stop)
        self.reply = self.open.return_value.__enter__.return_value
        self.reply.status = 200
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "slice.json"
        self.live = ["--execute", "--out", self.path]

    def invoke(self, *flags, status=0):
        out, log = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(log):
            self.assertEqual(
                collect.main(list(map(str, flags))), status, log.getvalue()
            )
        for private in (KEY, "hidden-token", "SECRET", "Pine"):
            self.assertNotIn(private, out.getvalue() + log.getvalue())
        return out.getvalue(), log.getvalue()

    def test_keyless_preview_and_aggregate_budget(self):
        with patch(
            "contributionbench.hosted._Metered._credential", side_effect=AssertionError
        ):
            output, _ = self.invoke("--budget", 0.05, "--stop", 10)
        plan = json.loads(output)
        self.assertEqual((plan["start"], plan["stop"], plan["requests"]), (0, 10, 10))
        self.assertEqual(plan["schedule_sha256"], design.fingerprint())
        self.assertEqual(plan["upper_usd"], 0.049462375)
        self.invoke("--budget", 0.049462374, "--stop", 10, *self.live, status=2)
        self.open.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_transfer_has_its_own_fingerprint_bounds_and_budget(self):
        fingerprint = "eca78f6c80f2972c3727e326a9bdcdc1a0544d89d44f16404ce544489ffbcffc"
        with patch(
            "contributionbench.hosted._Metered._credential", side_effect=AssertionError
        ):
            output, _ = self.invoke("--transfer", "--budget", 11)
            full = json.loads(output)
            self.assertEqual(full["schedule_sha256"], fingerprint)
            self.assertEqual(full["requests"], 2160)
            self.assertEqual((full["start"], full["stop"]), (0, 2160))
            output, _ = self.invoke("--transfer", "--budget", 0.08, "--stop", 10)
            short = json.loads(output)
            self.assertEqual(short["schedule_sha256"], fingerprint)
            self.assertEqual(short["upper_usd"], 0.076361125)
        self.invoke("--transfer", "--budget", 11, "--stop", 2161, *self.live, status=2)
        self.invoke(
            "--transfer", "--budget", 0.076361124, "--stop", 10, *self.live, status=2
        )
        # Even drift outside the requested slice invalidates the schedule.
        jobs = transfer.schedule()
        jobs[-1] = jobs[-2]
        with patch.object(transfer, "schedule", return_value=jobs):
            _, log = self.invoke(
                "--transfer", "--budget", 1, "--stop", 1, *self.live, status=2
            )
        self.assertIn("published plan", log)
        self.open.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_transfer_dispatches_only_the_selected_follow_up_slice(self):
        jobs = transfer.schedule()[4:7]
        answers = ["V", "J", "1 P -"]
        self.reply.read.side_effect = [
            response(job[0], answer) for job, answer in zip(jobs, answers, strict=True)
        ]
        self.invoke("--transfer", "--budget", 1, "--start", 4, "--stop", 7, *self.live)
        rows = json.loads(self.path.read_text(encoding="utf8"))
        self.assertEqual([r[2] for r in rows], answers)
        self.assertEqual([r[3] for r in rows], [[-2, -0.4, -5, 3], None, None])
        for i, (job, row, call) in enumerate(
            zip(jobs, rows, self.open.call_args_list, strict=True), 4
        ):
            model, _, _, task, prompt = job
            self.assertEqual(row[:2], [i, design.digest(prompt)])
            body = json.loads(call.args[0].data)
            self.assertEqual(body["input"], prompt)
            self.assertEqual(body["model"], model)
            self.assertEqual("top_logprobs" in body, task in design.PROBES)

    def test_invalid_ranges_flags_key_or_output_never_dispatch(self):
        for flags in (
            ["--execute"],
            ["--out", self.path],
            ["--exec", "--out", self.path],
        ):
            with self.assertRaises(SystemExit) as caught:
                self.invoke("--budget", 1, *flags)
            self.assertEqual(caught.exception.code, 2)
        for lo, hi in ((-1, 2), (3, 3), (5, 3), (1, len(self.jobs) + 1)):
            self.invoke(
                "--budget", 1, "--start", lo, "--stop", hi, *self.live, status=2
            )
        command = ["--budget", 1, "--stop", 2, *self.live]
        with patch.object(collect, "schedule", return_value=self.jobs[::-1]):
            self.invoke(*command, status=2)
        with patch.dict(os.environ, {}, clear=True):
            self.invoke(*command, status=2)
        self.assertFalse(self.path.exists())
        self.path.write_bytes(b"original")
        self.invoke(*command, status=2)
        self.assertEqual(self.path.read_bytes(), b"original")
        self.open.assert_not_called()

    def test_exact_requests_filtered_codes_and_per_row_metering(self):
        answers = [
            "1 A 1,2",
            "1 P -",
            "R",
            "V",
            "1 R 99",
            "SECRET",
            "J",
            "1 C -",
            "V EXTRA",
            "R",
        ]
        self.reply.read.side_effect = [
            response(job[0], answer) for job, answer in zip(self.jobs, answers)
        ]
        self.invoke("--budget", 0.049462375, "--stop", 10, *self.live)
        text = self.path.read_text(encoding="utf8")
        if os.name == "posix":
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        for private in (KEY, "hidden-token", "SECRET", "EXTRA", "Dahlia", "Pine"):
            self.assertNotIn(private, text)
        rows = json.loads(text)
        self.assertEqual(len(rows), 10)
        for i, (row, call) in enumerate(
            zip(rows, self.open.call_args_list, strict=True)
        ):
            model, _, _, task, prompt = self.jobs[i]
            request = call.args[0]
            self.assertEqual(request.get_header("Authorization"), "Bearer " + KEY)
            body = json.loads(request.data)
            j = design.MODELS.index(model)
            expected = {
                "model": model,
                "input": prompt,
                "reasoning": {"effort": "none" if j < 2 else "low"},
                "max_output_tokens": (128, 128, 384, 512)[j],
                "store": False,
                "service_tier": "default",
            }
            if task in design.PROBES:
                expected.update(
                    include=["message.output_text.logprobs"], top_logprobs=20
                )
            self.assertEqual(body, expected)
            charge = (24 + 5 * 5) * (100, 1000, 2000, 8000)[j] / 1e9
            code = "INVALID" if i in (4, 5, 8) else answers[i]
            token = [-2, -0.4, -5, 3] if i == 3 else None
            self.assertEqual(
                row, [i, design.digest(prompt), code, token, 24, 5, charge]
            )

    def test_transport_failure_preserves_only_complete_rows_without_retry(self):
        self.reply.read.side_effect = [
            response(self.jobs[2][0], "J"),
            TimeoutError(KEY + " SECRET"),
        ]
        _, log = self.invoke(
            "--budget", 1, "--start", 2, "--stop", 6, *self.live, status=2
        )
        self.assertIn("index 3", log)
        self.assertIn("unresolved reserve", log)
        rows = json.loads(self.path.read_text(encoding="utf8"))
        self.assertEqual([r[0] for r in rows], [2])
        self.assertEqual(self.open.call_count, 2)
