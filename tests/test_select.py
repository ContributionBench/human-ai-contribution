import json
import unittest
from pathlib import Path

from contributionbench import Case, select_prompt


class SelectTests(unittest.TestCase):
    def setUp(self):
        self.case = Case(
            "Do this", {"short": "abc", "long": "12345"}, {"u": {"text": "ok"}}
        )
        self.rows = [
            {"mask": m, "scores": {"u": s}}
            for m, s in [("11", 0.7), ("01", 1), ("10", 0.85), ("00", 0.1)]
        ]

    def test_best_default_and_explicit_threshold(self):
        self.assertEqual(select_prompt(self.case, self.rows)["mask"], "01")
        result = select_prompt(self.case, self.rows, min_score=0.8)
        self.assertEqual(result["mask"], "10")
        self.assertTrue(result["complete"])
        self.assertEqual(result["full_cost"], 10)
        self.assertEqual(result["selected_cost"], 4)
        self.assertEqual(result["full_score"], 0.7)
        self.assertEqual(
            select_prompt(self.case, self.rows, min_score=0.8, cost="fields")["mask"],
            "01",
        )

    def test_zero_and_partial(self):
        result = select_prompt(self.case, self.rows[::3], min_score=0)
        self.assertEqual(result["mask"], "00")
        self.assertFalse(result["complete"])
        self.assertNotIn("Do this", json.dumps(result))

    def test_reject_unsupported(self):
        for d in [
            self.rows[1:],
            [{"mask": "11", "losses": {"u": 0.2}}],
            self.rows[::3],
        ]:
            with self.assertRaises(ValueError):
                select_prompt(self.case, d, min_score=0.99)

    def test_gate_model_example(self):
        folder = Path(__file__).resolve().parents[1] / "examples"
        case = Case.from_json((folder / "lookup.json").read_text())
        result = select_prompt(case, json.loads((folder / "gates.json").read_text()))
        self.assertEqual(result["keep"], ["timetable"])
        self.assertEqual(result["drop"], ["other_train"])
        self.assertEqual((result["full_score"], result["score"]), (0, 1))

    def test_score_on_boundary_and_same_decimal_tie(self):
        case = Case(
            "choose",
            {"context": "extra"},
            {"a": {"text": "abc"}, "b": {"text": "xyz", "weight": 2}},
        )
        rows = [
            {"mask": "0", "scores": {"a": 0.4, "b": 1.0}},
            {"mask": "1", "scores": {"a": 1.0, "b": 1.0}},
        ]
        self.assertEqual(select_prompt(case, rows, min_score=0.8)["mask"], "0")
        self.assertEqual(
            select_prompt(case, rows, min_score=0.8000000000000002)["mask"], "1"
        )
        rows[1]["scores"] = {"a": 0.8, "b": 0.8}
        self.assertEqual(select_prompt(case, rows)["mask"], "0")
