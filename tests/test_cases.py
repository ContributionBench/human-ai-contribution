import json
import math
import unittest

from contributionbench import Case, audit, replay


class CaseTests(unittest.TestCase):
    def setUp(self):
        self.spec = {
            "instruction": "choose",
            "fields": {"item": "两项", "extra": "B"},
            "units": {"plan": {"text": "A\n", "weight": 3}, "second": {"text": "B"}},
        }
        self.case = Case(**self.spec)

    def test_prompt_and_schema_immutable(self):
        self.spec["fields"]["item"] = "edited"
        self.spec["units"]["second"]["text"] = "wrong"
        self.assertEqual(self.case.prompt("10"), "choose\n两项")
        self.assertEqual(self.case.prompt("01"), "choose\nB")
        self.assertEqual(self.case.prompt("00"), "choose")
        self.assertEqual(self.case.targets, ["A\n", "B"])
        with self.assertRaises(TypeError):
            self.case.fields["item"] = "overwrite"
        with self.assertRaises(ValueError):
            self.case.prompt("01x")
        self.assertNotIn("两项", repr(self.case))

    def test_strict_case(self):
        for text in ["{}", '{"a":0,"a":2}', "NaN", "1e999", '{"x":true}', '"a"']:
            with self.assertRaises(ValueError):
                Case.from_json(text)
        for key, value in [
            ("instruction", " "),
            ("fields", {"field": "\0"}),
            ("units", {"a": {"text": "A", "typo": 4}}),
            ("units", {"a": {"text": "a", "weight": True}}),
            ("units", {"a": {"text": "a", "weight": 0}}),
        ]:
            with self.assertRaises(ValueError):
                Case(**{**self.spec, key: value})

    def test_trace_reweight_only(self):
        data = {
            "case_sha256": self.case.fingerprint,
            "rows": [
                {"mask": m, "scores": {"second": 0, "plan": int(m[0])}}
                for m in ("00", "10", "01", "11")
            ],
        }
        self.assertEqual(replay(self.case, data, method="exact")["weighted"], 0.75)
        self.spec["units"]["plan"]["weight"] = 1
        self.assertEqual(replay(Case(**self.spec), data)["weighted"], 0.5)
        self.spec["fields"] = dict(reversed(self.spec["fields"].items()))
        with self.assertRaises(ValueError):
            replay(Case(**self.spec), data)

    def test_bad_observations(self):
        row = {"mask": "00", "scores": {"plan": 0, "second": 1}}
        for rows in [
            [row],
            [row, row],
            [row, {"mask": "01", "answers": {"plan": "A", "second": "B"}}],
            [{"mask": "x", "scores": {}}],
            [{"mask": "00", "scores": {"plan": 1}}],
            [{"mask": "00", "scores": {"plan": 2, "second": 0}}],
            [{"mask": "00", "losses": {"plan": math.nan, "second": 1}}],
            [{"mask": "00", "losses": {"plan": 0, "second": 1}, "scores": {}}],
            [{"mask": "00", "answers": {"plan": 1, "second": "B"}}],
            [dict(row, case_sha256="wrong")],
        ]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                replay(self.case, rows)

    def test_answers_compare_by_name(self):
        seen = []

        def run(prompt):
            seen.append(prompt)
            return {"second": "b", "plan": " A\n" if "两项" in prompt else None}

        r = audit(self.case, run, kind="answers", method="exact")
        self.assertEqual(len(set(seen)), 4)
        self.assertEqual(r["weighted"], 0.75)
        self.assertEqual(r["pooled"], 0.5)
        self.assertEqual(r["gains"], [1, 0])
        self.assertNotIn("两项", json.dumps(r, ensure_ascii=False))
        self.assertEqual(r["attributions"][1]["weighted"], 0)

    def test_losses_in_nats(self):
        def score(prompt):
            return {"second": 4, "plan": 1 if "两项" in prompt else 2}

        r = audit(self.case, score, kind="losses")
        self.assertAlmostEqual(r["weighted"], 0.375)
        self.assertAlmostEqual(r["pooled"], 1 / 6)
