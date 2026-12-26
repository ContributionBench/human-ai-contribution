"""Offline export, data integrity and HTML escaping checks."""

import json
import unittest
from copy import deepcopy
from html.parser import HTMLParser

from contributionbench.core import analyze
from contributionbench.report import render_html


class _ReportReader(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_data = False
        self.payload = ""
        self.resources = []
        self.scripts = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script":
            self.scripts += 1
            self.in_data = attrs.get("type") == "application/json"
        for key in ("href", "src", "action"):
            if key in attrs and attrs[key] != "data:,":
                self.resources.append(attrs[key])

    def handle_data(self, text):
        if self.in_data:
            self.payload += text

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_data = False


class ReportTests(unittest.TestCase):
    def check_export(self, result):
        original = deepcopy(result)
        html = render_html(result)
        self.assertEqual(result, original)
        self.assertEqual(html, render_html(result))
        reader = _ReportReader()
        reader.feed(html)
        reader.close()
        self.assertEqual(reader.resources, [])
        self.assertEqual(reader.scripts, 2)
        self.assertEqual(json.loads(reader.payload), result)
        self.assertIn("default-src 'none'", html)
        return html

    def test_both_metrics_and_all_methods(self):
        for mode in ("loss", "utility"):
            for method in ("loo", "exact", "sample"):
                with self.subTest(mode=mode, method=method):
                    result = analyze(
                        ["quantity", "dispatch"], {"plan": 3, "code": 0},
                        lambda mask: [int(bit) for bit in mask],
                        mode=mode, method=method, samples=5, seed=0,
                    )
                    self.check_export(result)

    def test_labels_never_become_markup(self):
        result = analyze(["unit"], {"label": 1}, lambda mask: [1])
        label = '</script><img src=x onerror="alert(1)"><!-- & \u2028'
        result["fields"][0] = result["units"][0] = label
        result["attributions"][0]["field"] = label
        html = self.check_export(result)
        self.assertNotIn("<img", html)
        self.assertNotIn("innerHTML", html)

    def test_nonfinite_numbers_cannot_break_json(self):
        for bad in (float("nan"), float("-inf"), float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_html({"weighted": bad})


if __name__ == "__main__":
    unittest.main()
