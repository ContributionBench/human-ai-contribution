"""Offline suite report privacy, serialization and schema checks."""

import json
import re
import unittest

from contributionbench.suite import optimize
from contributionbench.suite_report import render_suite


def sample(status="rejected", verify_count=2):
    inputs = [
        {
            "id": f"{split}{i}",
            "split": split,
            "input": f"PRIVATE-INPUT-{split}{i}",
            "expected": {"route": "PRIVATE-ANSWER", "track": "PRIVATE-KEY"},
            "protected": ["route"],
        }
        for split, n in [("dev", 2), ("verify", verify_count)]
        for i in range(n)
    ]

    def score(case, mask, repeat):
        if status == "unchanged":
            return {"route": mask == "11", "track": 1}
        failed = status == "rejected" and case["id"] == "verify0" and repeat == 2
        return {
            "route": mask != "00" and not (failed and mask == "10"),
            "track": not failed or mask == "10",
        }

    result = optimize(
        ["rule", "example"],
        inputs,
        score,
        repeats=2,
        costs={"11": 150, "10": 83, "01": 122, "00": 55},
    )
    result.update(model="custom", locked=["base"], fingerprint="a" * 64)
    return result


class ReportTests(unittest.TestCase):
    def read(self, result):
        html = render_suite(result)
        raw = re.search(
            r'<script id="data" type="application/json">(.*?)</script>', html
        )
        self.assertIsNotNone(raw)
        return html, json.loads(raw[1])

    def test_decision_and_details(self):
        for status in ("rejected", "verified", "unchanged"):
            with self.subTest(status=status):
                result = sample(status)
                html, data = self.read(result)
                self.assertEqual(data["status"], status)
                self.assertEqual(data["candidates"], result["candidates"])
                self.assertEqual(data["verify"]["cases"], result["verify"]["cases"])
                self.assertEqual(
                    data["interactions"], [] if status == "unchanged" else ["00"]
                )
                self.assertEqual(html, render_suite(result))

    def test_private_payloads_and_markup(self):
        result = sample()
        result["prompt"] = "PRIVATE-PROMPT"
        result["verify"]["cases"][0]["answer"] = "PRIVATE-REPLY"
        result["candidates"][-1]["notes"] = "PRIVATE-NOTE"
        result["usage"] = {
            "input_tokens": 60,
            "output_tokens": 30,
            "estimated_usd": 0.001,
            "key": "PRIVATE-KEY",
        }
        result["model"] = "</script><img src=x onerror=alert(1)> & \u2028"
        html, data = self.read(result)
        self.assertNotIn("PRIVATE", html)
        self.assertNotIn("<img", html)
        self.assertNotIn("innerHTML", html)
        self.assertNotIn("fetch(", html)
        self.assertIn("default-src 'none'", html)
        self.assertEqual(data["model"], result["model"])
        self.assertEqual(data["usage"]["output_tokens"], 30)
        self.assertEqual(html.count("</script>"), 2)

    def test_non_finite_value(self):
        result = sample()
        result["dev"]["score"] = float("inf")
        with self.assertRaises(ValueError):
            render_suite(result)

    def test_bare_result(self):
        result = sample("verified", verify_count=1)
        for key in ("locked", "model", "fingerprint"):
            del result[key]
        _, data = self.read(result)
        self.assertEqual(data["unit"], "cost units")
        self.assertIsNone(data["verify"]["ci95"])
