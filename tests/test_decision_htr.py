"""Test label-swapped decision scores and replay with a simulated transport."""

import io
import json
import math
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

from contributionbench import decision_htr, plan_probe, probe_decision, replay_probe
from contributionbench.cli import main
from contributionbench.decision_htr import code_probability, token_evidence

CASE = {
    "instruction": "Read the private docket. Pick one route.",
    "reference": "The package needs a route.",
    "prompt": "The package must go to 雨.",
    "choices": ["雨", "Dahlia"],
    "target": 0,
}
# K, V in request order. The unlisted probability mass must stay unallocated.
PROBS = ((0.18, 0.65), (0.65, 0.19), (0.25, 0.55), (0.63, 0.32))
MODEL = "gpt-6-luna"
KEY = "mock-credential-only"


def summaries():
    return [[math.log(k), math.log(v), math.log(0.025), 3] for k, v in PROBS]


def first_step(k, v):
    options = [("K", k), ("V", v), ("private-token", 0.025)]
    top = [
        {"token": token, "logprob": math.log(p)}
        for token, p in sorted(options, key=lambda row: -row[1])
    ]
    return {**top[0], "top_logprobs": top}


class DecisionScoreTests(unittest.TestCase):
    def test_clip_each_mapping_then_average_then_take_logs(self):
        result = decision_htr([0, 0.6], [1, 0.2])
        self.assertAlmostEqual(result["reference_probability"], 0.305)
        self.assertAlmostEqual(result["prompt_probability"], 0.595)
        self.assertAlmostEqual(result["reference_nats"], -math.log(0.305))
        self.assertAlmostEqual(result["prompt_nats"], -math.log(0.595))
        self.assertAlmostEqual(result["htr"], 1 - math.log(0.595) / math.log(0.305))
        self.assertAlmostEqual(result["shift"], 0.29)
        self.assertAlmostEqual(result["by_mapping"][0], 0.98)
        self.assertAlmostEqual(result["by_mapping"][1], -0.4)
        self.assertTrue(result["opposite_directions"])
        lost = decision_htr([1, 1], [0, 0])
        self.assertLess(lost["htr"], -100)
        self.assertFalse(lost["opposite_directions"])
        self.assertEqual(decision_htr([0, 1], [0, 1])["htr"], 0)

    def test_adjacent_probabilities_keep_the_direction_of_the_shift(self):
        for start in (0.048, 0.1, 0.3):
            for direction in (0.0, 1.0):
                end = math.nextafter(start, direction)
                result = decision_htr([start, start], [end, end])
                self.assertEqual(result["shift"], end - start)
                self.assertGreater(result["htr"] * result["shift"], 0)
        self.assertEqual(decision_htr([0.048] * 2, [0.048] * 2)["htr"], 0)
        # A well-separated pair still uses the original expression exactly.
        large = decision_htr([0.23] * 2, [0.79] * 2)
        self.assertEqual(large["htr"], 1 - math.log(0.79) / math.log(0.23))

    def test_missing_mapping_and_malformed_probabilities(self):
        result = decision_htr([None, 0.3], [0.4, 0.8])
        for key in ("htr", "shift", "opposite_directions", "reference_nats"):
            self.assertIsNone(result[key])
        self.assertEqual(result["by_mapping"], [None, 0.5])
        self.assertAlmostEqual(result["prompt_probability"], 0.6)
        for row in (
            None,
            "01",
            [],
            [1],
            [1, 0, 1],
            *([0, v] for v in (True, "0", -0.1, 1.1, math.nan, math.inf, 10**1000)),
        ):
            for a, b in ((row, [0, 1]), ([0, 1], row)):
                with self.assertRaises(ValueError):
                    decision_htr(a, b)

    def test_missing_code_must_have_an_unambiguous_clipped_value(self):
        for cutoff in (0.001, 0.01, 0.011):
            evidence = [math.log(0.8), None, math.log(cutoff), 3]
            self.assertAlmostEqual(code_probability("K", evidence), 0.8)
            self.assertEqual(
                code_probability("V", evidence), 0.01 if cutoff <= 0.01 else None
            )
        # The extra residual assumption is opt-in, never the default.
        top = [None, math.log(0.995), math.log(0.995), 1]
        self.assertIsNone(code_probability("K", top))
        self.assertEqual(code_probability("K", top, residual=True), 0.01)
        self.assertIsNone(code_probability("K", None))
        with self.assertRaises(ValueError):
            code_probability("X", None)

    def test_residual_bound_allows_for_log_rounding(self):
        # A nominal 99% leaves slightly more than 1% after the 1e-6 tolerance.
        for observed, expected in ((0.99, None), (0.990002, 0.01)):
            logp = math.log(observed)
            evidence = [logp, None, logp, 1]
            self.assertEqual(code_probability("V", evidence, residual=True), expected)
            self.assertAlmostEqual(
                code_probability("K", evidence, residual=True), observed
            )
        self.assertIsNone(code_probability("V", None, residual=True))

    def test_bad_numeric_evidence_is_rejected(self):
        for evidence in (
            {},
            [],
            [None, None, -8, 20],
            [0, -1, -1, 2],
            [-1, -2, -2, 1],
            [-1, -2, -3, 2],
            [-4, None, -2, 3],
            [-1, None, -1, 3],
            [-1, None, -9, 21],
            [-1, None, -1, True],
            [True, None, -1, 2],
            [-1, None, math.nan, 2],
            [math.inf, None, -4, 2],
        ):
            with self.subTest(evidence=evidence), self.assertRaises(ValueError):
                code_probability("K", evidence)

    def test_first_token_must_begin_the_reply(self):
        for k, v in ((0.8, 0.1), (0.1, 0.8)):
            first = first_step(k, v)
            code = first["token"]
            self.assertIsNotNone(token_evidence(code + "\r\n", first))
            for prefix in (" ", "\n", "\t", "\u3000"):
                with self.subTest(code=code, prefix=prefix):
                    self.assertIsNone(token_evidence(prefix + code, first))
                    spaced = {**first, "token": prefix + code}
                    self.assertIsNone(token_evidence(prefix + code, spaced))

    def test_token_evidence_checks_the_entire_top_list_before_discarding_text(self):
        first = first_step(*PROBS[0])
        self.assertEqual(token_evidence("V\n", first), summaries()[0])
        self.assertIsNone(token_evidence("V", {**first, "logprob": -0.99}))
        for bad in ("K", "V.", "v", None, []):
            self.assertIsNone(token_evidence(bad, first))
        top = first["top_logprobs"]
        for bad in (None, {}, [], [top[0]] * 2, [top[1]], [top[0], {}]):
            self.assertIsNone(token_evidence("V", {**first, "top_logprobs": bad}))
        for edit in (
            {"token": None},
            {"token": []},
            {"logprob": True},
            {"logprob": math.nan},
            {"logprob": 0.1},
            {"logprob": -0.5},
        ):
            # The tiny fourth entry prevents a minimum-only check detecting
            # excess probability mass or a bad non-code log probability.
            bad = deepcopy(first)
            bad["top_logprobs"][2].update(edit)
            bad["top_logprobs"].append({"token": "other", "logprob": -20.0})
            self.assertIsNone(token_evidence("V", bad))


class ProbeTests(unittest.TestCase):
    def test_residual_bound_is_explicit_for_each_measurement_and_replay(self):
        rows = summaries()
        top = math.log(0.995)
        rows[0] = [None, top, top, 1]  # K missing in the first reference.
        rows[3] = [top, None, top, 1]  # V missing in the swapped reference.
        primary = probe_decision(CASE, Mock(side_effect=rows))
        self.assertIsNone(primary["htr"])
        self.assertNotIn("residual_bound", primary)
        self.assertNotIn("residual_recoveries", primary)
        alternate = probe_decision(CASE, Mock(side_effect=rows), residual=True)
        self.assertIs(alternate["residual_bound"], True)
        self.assertEqual(alternate["residual_recoveries"], [0, 3])
        self.assertEqual(alternate["observations"], rows)
        self.assertEqual(alternate["probe_sha256"], primary["probe_sha256"])
        self.assertEqual(alternate["reference_probability"], 0.01)
        self.assertAlmostEqual(alternate["shift"], 0.59)
        self.assertEqual(replay_probe(CASE, primary, residual=True), alternate)
        self.assertEqual(replay_probe(CASE, alternate), primary)
        alternate["residual_recoveries"].clear()
        self.assertEqual(
            replay_probe(CASE, alternate, residual=True)["residual_recoveries"], [0, 3]
        )

    def test_residual_bound_leaves_other_missing_observations_unresolved(self):
        rows = summaries()
        rows[0] = None
        rows[1] = [None, math.log(0.8), math.log(0.8), 1]
        rows[2] = [math.log(0.8), None, math.log(0.01), 2]
        result = probe_decision(CASE, Mock(side_effect=rows), residual=True)
        self.assertIsNone(result["htr"])
        self.assertEqual(result["residual_recoveries"], [])
        self.assertAlmostEqual(result["by_mapping"][1], 0.01 - 0.32)

    def test_residual_requires_a_boolean_before_any_calls(self):
        guard = Mock()
        saved = probe_decision(CASE, Mock(side_effect=summaries()))
        for value in ("false", 1, None):
            with self.assertRaisesRegex(ValueError, "residual"):
                probe_decision(CASE, guard, residual=value)
            with self.assertRaisesRegex(ValueError, "residual"):
                replay_probe(CASE, saved, residual=value)
            with self.assertRaisesRegex(ValueError, "residual"):
                code_probability("K", None, residual=value)
        guard.assert_not_called()

    def test_crossed_prompts_hide_the_target_and_decode_absolute_probabilities(self):
        prompts = plan_probe(CASE)
        other = {**CASE, "target": 1}
        self.assertEqual(plan_probe(other), prompts)
        for text, record, labels in zip(
            prompts,
            ("reference", "prompt", "prompt", "reference"),
            ("KV", "KV", "VK", "VK"),
            strict=True,
        ):
            self.assertEqual(
                text.splitlines(),
                [
                    CASE["instruction"],
                    CASE[record],
                    f"{labels[0]} = 雨",
                    f"{labels[1]} = Dahlia",
                    f"Reply with just one letter, {labels[0]} or {labels[1]}.",
                ],
            )
        for case, before, after in ((CASE, 0.25, 0.60), (other, 0.64, 0.22)):
            predictor = Mock(side_effect=summaries())
            r = probe_decision(case, predictor)
            self.assertEqual(predictor.call_args_list, [call(p) for p in prompts])
            self.assertEqual(r["requests"], 4)
            self.assertAlmostEqual(r["reference_probability"], before)
            self.assertAlmostEqual(r["prompt_probability"], after)
            self.assertAlmostEqual(r["shift"], after - before)
            self.assertAlmostEqual(r["htr"], 1 - math.log(after) / math.log(before))
            self.assertNotIn("Dahlia", json.dumps(r))

    def test_invalid_plan_precedes_any_callback(self):
        guard = Mock()
        for change in (
            {"extra": 1},
            {"instruction": " "},
            {"reference": CASE["prompt"] + " "},
            {"prompt": "\0"},
            {"prompt": "雨" * 20001},
            {"choices": ["a"]},
            {"choices": ["a", "a"]},
            {"choices": ["a ", "b"]},
            {"choices": ["a\nb", "c"]},
            {"choices": ["a", "\ud800"]},
            {"target": True},
            {"target": 0.0},
            {"target": 2},
        ):
            with self.assertRaises(ValueError):
                probe_decision({**CASE, **change}, guard)
        guard.assert_not_called()
        with self.assertRaises(TypeError):
            probe_decision(CASE, None)
        failing = Mock(side_effect=ValueError("stop"))
        with self.assertRaisesRegex(ValueError, "stop"):
            probe_decision(CASE, failing)
        failing.assert_called_once()
        broken = Mock(return_value=[None, None, -9, 10])
        with self.assertRaises(ValueError):
            probe_decision(CASE, broken)
        broken.assert_called_once()

    def test_callback_cannot_change_plan_or_reuse_prior_results(self):
        case = deepcopy(CASE)
        buffer, responses = [], iter(summaries())

        def score(_):
            case.clear()
            buffer[:] = next(responses)
            return buffer

        result = probe_decision(case, score)
        buffer.clear()
        self.assertEqual(result["observations"], summaries())
        self.assertAlmostEqual(result["shift"], 0.35)
        self.assertEqual(replay_probe(CASE, result), result)

    def test_replay_recomputes_derived_values_and_binds_target_and_all_inputs(self):
        result = probe_decision(CASE, Mock(side_effect=summaries()))
        saved = {
            **json.loads(json.dumps(result, allow_nan=False)),
            "htr": -999,
            "shift": 0,
        }
        replay = replay_probe(CASE, saved)
        saved["observations"][0].clear()
        self.assertEqual(result, replay)
        for edit in (
            {"target": 1},
            {"choices": CASE["choices"][::-1]},
            {"reference": "new reference"},
            {"prompt": "new prompt"},
            {"instruction": "new instruction"},
        ):
            with self.assertRaises(ValueError):
                replay_probe({**CASE, **edit}, result)
        for trace in (
            None,
            {},
            saved,
            {**result, "observations": summaries()[:-1]},
            {**result, "probe_sha256": "0" * 64},
        ):
            with self.assertRaises(ValueError):
                replay_probe(CASE, trace)


def response(k, v, model=MODEL, *, missing=False):
    step = first_step(k, v)
    block = {"type": "output_text", "text": step["token"]}
    if not missing:
        block["logprobs"] = [step]
    return json.dumps(
        {
            "model": model,
            "service_tier": "default",
            "status": "completed",
            "usage": {"input_tokens": 34, "output_tokens": 1},
            "output": [
                {"type": "reasoning"},
                {"type": "message", "status": "completed", "content": [block]},
            ],
        }
    ).encode()


class ProbeCliTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.case = root / "case.json"
        self.case.write_text(json.dumps(CASE), encoding="utf-8-sig")
        self.path = root / "trace.json"
        self.args = ["decision-htr", str(self.case)]
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        network = patch("contributionbench.hosted.build_opener")
        self.open = network.start().return_value.open
        self.addCleanup(network.stop)
        self.reply = self.open.return_value.__enter__.return_value
        self.reply.status = 200

    def invoke(self, *flags, status=0):
        out, log = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(log):
            self.assertEqual(
                main(self.args + list(map(str, flags))), status, log.getvalue()
            )
        for private in (
            KEY,
            "private-token",
            "private docket",
            "Dahlia",
            "package",
            "雨",
        ):
            self.assertNotIn(private, out.getvalue() + log.getvalue())
        return out.getvalue(), log.getvalue()

    def test_keyless_exact_budget_preview_and_invalid_paid_settings(self):
        for model, scale in ((MODEL, 1), ("gpt-6.1-terra", 10)):
            # Input prices and output cap derived independently of the adapter.
            n = sum(len(t.encode()) + 64 for t in plan_probe(CASE))
            bound = scale * (125 * n + 500 * 4 * 128) / 1_000_000_000
            args = ["--model", model, "--budget", bound]
            with patch(
                "contributionbench.hosted._Metered._credential",
                side_effect=AssertionError,
            ):
                out, log = self.invoke(*args, "--json", "-")
            plan = json.loads(out)
            self.assertEqual((plan["requests"], plan["upper_usd"]), (4, bound))
            self.assertIn(f"${bound:.9f}", log)
            self.assertIn("Preview only", log)
            self.invoke(*args, "--execute", status=2)
            with patch.dict(os.environ, {"OPENAI_API_KEY": KEY}):
                self.invoke(
                    "--model", model, "--budget", bound - 1e-9, "--execute", status=2
                )
                self.invoke(*args, "--execute", "--json", self.case, status=2)
                self.invoke("--model", model, "--execute", status=2)
                with self.assertRaises(SystemExit) as caught:
                    self.invoke(*args, "--exec")
                self.assertEqual(caught.exception.code, 2)
        with self.assertRaises(SystemExit):
            self.invoke("--model", "gpt-6.3-astra", "--budget", 1, "--execute")
        self.open.assert_not_called()

    def test_real_parser_private_output_and_offline_round_trip(self):
        self.reply.read.side_effect = [response(k, v) for k, v in PROBS]
        with patch.dict(os.environ, {"OPENAI_API_KEY": KEY}):
            out, _ = self.invoke(
                "--model", MODEL, "--budget", 1, "--execute", "--json", self.path
            )
        self.assertIn("Decision H_TR", out)
        self.assertEqual(self.open.call_count, 4)
        for invocation, prompt in zip(
            self.open.call_args_list, plan_probe(CASE), strict=True
        ):
            request = invocation.args[0]
            self.assertEqual(request.get_header("Authorization"), "Bearer " + KEY)
            self.assertNotIn(KEY.encode(), request.data)
            body = json.loads(request.data)
            self.assertEqual(body["input"], prompt)
            self.assertEqual(body["model"], MODEL)
            self.assertEqual(body["reasoning"], {"effort": "none"})
            self.assertEqual(body["max_output_tokens"], 128)
            self.assertFalse(body["store"])
            self.assertEqual(body["include"], ["message.output_text.logprobs"])
            self.assertEqual(body["top_logprobs"], 20)
            self.assertNotIn("target", body)
        text = self.path.read_text(encoding="utf8")
        for private in (KEY, "private-token", "private docket", "Dahlia", "package"):
            self.assertNotIn(private, text)
        if os.name == "posix":
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        saved = json.loads(text)
        self.assertEqual(saved["usage"]["requests"], 4)
        self.assertEqual(saved["usage"]["reserved_usd"], 0)
        self.assertEqual(saved["observations"], summaries())
        self.assertAlmostEqual(saved["shift"], 0.35)
        replay = ["--observations", self.path, "--json", "-"]
        with patch(
            "contributionbench.hosted._Metered._credential", side_effect=AssertionError
        ):
            out, _ = self.invoke(*replay)
        self.assertEqual(json.loads(out), replay_probe(CASE, saved))
        for flags in (("--execute",), ("--budget", 1)):
            self.invoke(*replay, *flags, status=2)
        self.case.write_text(json.dumps({**CASE, "target": 1}), encoding="utf8")
        self.invoke(*replay, status=2)
        self.open.assert_called()
        self.assertEqual(self.open.call_count, 4)

    def test_incomplete_token_data_is_replayable_with_no_score(self):
        self.reply.read.side_effect = [
            response(k, v, missing=i == 2) for i, (k, v) in enumerate(PROBS)
        ]
        with patch.dict(os.environ, {"OPENAI_API_KEY": KEY}):
            out, log = self.invoke(
                "--model",
                MODEL,
                "--budget",
                1,
                "--execute",
                "--json",
                self.path,
                status=1,
            )
        self.assertEqual(out, "")
        self.assertIn("No score", log)
        saved = json.loads(self.path.read_text(encoding="utf8"))
        self.assertIsNone(saved["observations"][2])
        self.assertIsNone(saved["htr"])
        self.assertIsNone(saved["shift"])
        self.assertIsNone(saved["opposite_directions"])
        saved["htr"] = 1
        self.path.write_text(json.dumps(saved), encoding="utf8")
        out, _ = self.invoke("--observations", self.path, "--json", "-", status=1)
        self.assertIsNone(json.loads(out)["htr"])
        out, _ = self.invoke(
            "--observations", self.path, "--residual-bound", "--json", "-", status=1
        )
        self.assertIsNone(json.loads(out)["htr"])
        self.assertEqual(json.loads(out)["residual_recoveries"], [])
        self.assertEqual(self.open.call_count, 4)

    def test_residual_bound_in_preview_measurement_and_replay(self):
        args = ["--model", MODEL, "--budget", 1]
        default, _ = self.invoke(*args, "--json", "-")
        out, log = self.invoke(*args, "--residual-bound", "--json", "-")
        self.assertIn("Residual bound enabled", log)
        self.assertEqual(
            json.loads(out), {**json.loads(default), "residual_bound": True}
        )
        self.open.assert_not_called()

        first = json.loads(response(*PROBS[0]))
        step = first["output"][-1]["content"][0]["logprobs"][0]
        top = {"token": "V", "logprob": math.log(0.995)}
        step.update(top, top_logprobs=[top])
        self.reply.read.side_effect = [
            json.dumps(first).encode(),
            *(response(*p) for p in PROBS[1:]),
        ]
        with patch.dict(os.environ, {"OPENAI_API_KEY": KEY}):
            _, log = self.invoke(
                *args, "--residual-bound", "--execute", "--json", self.path
            )
        self.assertIn("Recovered 1 of 4", log)
        saved = json.loads(self.path.read_text(encoding="utf8"))
        self.assertIs(saved["residual_bound"], True)
        self.assertEqual(saved["residual_recoveries"], [0])
        self.assertAlmostEqual(saved["shift"], 0.435)
        self.assertEqual(saved.pop("usage")["requests"], 4)

        replay = ["--observations", self.path, "--json", "-"]
        out, _ = self.invoke(*replay, status=1)
        self.assertIsNone(json.loads(out)["htr"])
        out, log = self.invoke(*replay, "--residual-bound")
        self.assertIn("Recovered 1 of 4", log)
        self.assertEqual(json.loads(out), saved)
        self.invoke(*replay, "--residual-bound", "--execute", status=2)
        self.invoke(*replay, "--residual-bound", "--budget", 1, status=2)
        self.assertEqual(self.open.call_count, 4)

    def test_transport_failure_keeps_reserve_and_discards_partial_report(self):
        self.reply.read.side_effect = [
            response(*PROBS[0]),
            TimeoutError(KEY + " private-token"),
        ]
        with patch.dict(os.environ, {"OPENAI_API_KEY": KEY}):
            out, log = self.invoke(
                "--model",
                MODEL,
                "--budget",
                1,
                "--execute",
                "--json",
                self.path,
                status=2,
            )
        self.assertEqual(out, "")
        self.assertIn("unresolved reserve", log)
        self.assertNotIn("unresolved reserve $0.000000000", log)
        self.assertEqual(self.open.call_count, 2)
        self.assertFalse(self.path.exists())
