"""Regression checks for capped completions, numeric fidelity and safe errors."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from email.message import Message
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from contributionbench import Case, analyze, plan, replay, select_prompt
from contributionbench.cli import main, parse_threshold
from contributionbench.gguf import GGUFScorer
from contributionbench.server import _Handler


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.spec = {
            "instruction": "Say hello.",
            "fields": {"extra": "Now."},
            "units": {"reply": {"text": "Hello"}},
        }
        self.case = Case(**self.spec)
        self.rows = [
            {"mask": "0", "scores": {"reply": 0}, "truncated": True},
            {"mask": "1", "scores": {"reply": 1}, "truncated": False},
        ]
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "case.json"
        self.path.write_text(json.dumps(self.spec), encoding="utf8")

    def cli(self, action, *options, status=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main([action, str(self.path), *map(str, options)])
        self.assertEqual(code, status, err.getvalue())
        if status == 2:
            self.assertEqual(out.getvalue(), "")
            return err.getvalue()
        return json.loads(out.getvalue())

    def test_early_stop_flags_survive_json_and_jsonl_roundtrip(self):
        class Local:
            def __call__(self, prompt):
                self.truncated = "Now." not in prompt
                return "Hello"

        trace = self.root / "new.json"
        copy = self.root / "copy.jsonl"
        with patch("contributionbench.generate.GGUFGenerator") as load:
            load.return_value.__enter__.return_value = Local()
            fresh = self.cli(
                "run", "--model", "dummy", "--generate", "--trace", trace, "--json", "-"
            )
        self.assertEqual(fresh["baseline"], [0])
        self.assertEqual(fresh["full"], [1])
        self.assertEqual(fresh["truncated_masks"], ["0"])
        raw = trace.read_text(encoding="utf8")
        self.assertNotIn("Hello", raw)
        self.assertEqual(json.loads(raw)["rows"], self.rows)
        self.assertEqual(replay(self.case, json.loads(raw)), fresh)
        restored = self.cli(
            "run", "--observations", trace, "--trace", copy, "--json", "-"
        )
        self.assertEqual(restored, fresh)
        self.assertEqual(self.cli("run", "--observations", copy, "--json", "-"), fresh)
        lines = copy.read_text(encoding="utf8").splitlines()
        self.assertEqual([json.loads(x)["truncated"] for x in lines], [True, False])

    def test_legacy_scores_retain_behavior(self):
        legacy = [dict(mask=r["mask"], scores=r["scores"]) for r in self.rows]
        self.assertNotIn("truncated_masks", replay(self.case, legacy))
        self.assertEqual(select_prompt(self.case, legacy, min_score=0)["mask"], "0")

    def test_select_excludes_truncations_even_at_zero(self):
        result = select_prompt(self.case, self.rows, min_score=0)
        self.assertEqual(result["mask"], "1")
        self.assertEqual(result["tested"], 1)
        self.assertFalse(result["complete"])
        self.rows[1].update(truncated=True, scores={"reply": 0})
        with self.assertRaisesRegex(ValueError, "Full prompt was truncated"):
            select_prompt(self.case, self.rows)

    def test_invalid_truncation_metadata(self):
        for bad in [
            {"scores": {"reply": 1}, "truncated": True},
            {"scores": {"reply": 0}, "truncated": 1},
            {"scores": {"reply": 0}},
            {"losses": {"reply": 0}, "truncated": False},
            {"answers": {"reply": None}, "truncated": False},
        ]:
            with self.subTest(row=bad), self.assertRaises(ValueError):
                replay(self.case, [dict(bad, mask="0"), self.rows[1]])

    def test_select_rejects_rounded_cli_threshold(self):
        data = self.root / "scores.json"
        data.write_text(json.dumps(self.rows), encoding="utf8")
        error = self.cli(
            "select", "--observations", data, "--min-score", "0.50000000000000001",
            "--json", status=2,
        )
        self.assertIn("lose precision", error)


class NumericalTests(unittest.TestCase):
    def test_integral_losses_are_exact_or_rejected(self):
        with self.assertRaisesRegex(ValueError, "lose precision"):
            analyze(["a"], {"x": 1}, lambda m: [2**53 + int(m)], method="exact")
        with self.assertRaisesRegex(ValueError, "lose precision"):
            analyze(["a"], {"x": 2**53 + 1}, lambda _: [1])
        # These integers are both representable. Their shortest printed float
        # forms can obscure the true difference of 256.
        result = analyze(
            ["a"], {"x": 1}, lambda m: [2**60 + int(m) * 256], method="exact"
        )
        self.assertEqual(result["attributions"][0]["weighted"], -256 / 2**60)

    def test_threshold_roundtrip(self):
        for text in ("-0.01", "nan", "1e-400", "1.00000000000000001", "abc"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_threshold(text)
        self.assertIsNone(parse_threshold(None))
        self.assertEqual(parse_threshold("0.8000"), 0.8)

    def test_signed_seeds_preserve_positive_plans(self):
        opts = {"method": "sample", "samples": 1}
        self.assertEqual(
            plan(5, seed=42, **opts),
            ["00000", "11111", "00010", "01010", "01110", "01111"],
        )
        negative = plan(5, seed=-42, **opts)
        self.assertNotEqual(negative, plan(5, seed=42, **opts))
        self.assertEqual(negative, plan(5, seed=-42, **opts))

    def test_missing_field_score_has_no_standard_error(self):
        value = analyze(
            list("abcde"), {"x": 1}, lambda m: [1e-7 if m[0] == "0" else 1e308],
            method="sample", samples=5,
        )
        field = value["attributions"][0]
        for key in ("weighted", "pooled"):
            self.assertIsNone(field[key])
            self.assertIsNone(field["permutation_se"][key])


class PrivateErrorTests(unittest.TestCase):
    def post(self, scorer):
        # Run only the response handler, with an in-memory request and no socket.
        handler = object.__new__(_Handler)
        handler.server = SimpleNamespace(scorer=scorer)
        handler._allowed = lambda: True
        handler.path = "/score"
        body = json.dumps({"prompt": "private", "output": "test"}).encode()
        handler.rfile = io.BytesIO(body)
        handler.headers = Message()
        handler.headers["Content-Type"] = "application/json"
        handler.headers["Content-Length"] = str(len(body))
        handler._send = Mock()
        handler.do_POST()
        status, _, data = handler._send.call_args.args
        self.assertEqual(status, 400)
        return json.loads(data)["error"]

    def test_custom_value_error_is_private(self):
        def fail(prompt, units):
            raise ValueError("private-scorer-state")

        self.assertNotIn("private", self.post(fail))

    def test_builtin_context_error_is_actionable(self):
        scorer = object.__new__(GGUFScorer)
        scorer._backend = SimpleNamespace(context=2)
        scorer._prefix = lambda _: [0, 1]
        scorer._backend.encode = lambda *a, **kw: ([0], [b"test"])
        scorer.template = "chatml"
        self.assertIn("exceeding context 2", self.post(scorer))
