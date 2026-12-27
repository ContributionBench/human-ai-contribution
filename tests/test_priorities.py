"""Optional Playwright checks of the calculator without a model or network."""

import json
import os
import unittest

from contributionbench.calculator import calculator_html
from contributionbench.pair import influence

try:
    from playwright.sync_api import Error, sync_playwright
except ImportError:
    sync_playwright = None


@unittest.skipUnless(sync_playwright, "Install Playwright to run the browser checks")
class PriorityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        binary = os.environ.get("CHROMIUM_EXECUTABLE")
        try:
            cls.browser = pw.chromium.launch(executable_path=binary)
        except Error as error:
            if not binary and "Executable doesn't exist" in str(error):
                raise unittest.SkipTest("Install Playwright Chromium") from error
            raise
        cls.addClassCleanup(cls.browser.close)

    def open_calculator(self, *, live=False):
        page = self.browser.new_page()
        self.addCleanup(page.close)
        page.set_default_timeout(5000)
        self.errors = []
        page.on("pageerror", lambda error: self.errors.append(str(error)))
        origin = "http://127.0.0.1/"
        html = calculator_html(live=live)
        self.calls = []

        def intercept(route):
            request = route.request
            if request.url == origin:
                route.fulfill(content_type="text/html", body=html)
            elif live and request.url == origin + "score" and request.method == "POST":
                self.calls.append(request.post_data_json)
                status = 400 if "error" in self.response else 200
                route.fulfill(json=self.response, status=status)
            else:
                self.errors.append("Unexpected request")
                route.abort()

        page.route("**/*", intercept)
        page.goto(origin)
        if live:
            page.select_option("#engine", "text")
            page.select_option("#example", "0")
            # Simulate a local evaluator with independent, known passage losses.
            self.response = influence(
                page.input_value("#prompt"),
                page.input_value("#output"),
                lambda prompt, units: [1 if prompt else 4] * len(units),
            )
        self.page = page
        self.selects = page.locator("#passages select")
        page.click("#weights")
        self.selects.nth(0).select_option("3")
        self.selects.nth(1).select_option("0")
        return page

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def download(self):
        with self.page.expect_download() as action:
            self.page.click("#download")
        raw = action.value.path().read_text(encoding="utf-8")
        for field in ["#prompt", "#output", "#baseline"]:
            content = self.page.input_value(field)
            if content:
                self.assertNotIn(json.dumps(content, ensure_ascii=False), raw)
        payload = json.loads(raw)
        for part in payload["passages"]:
            for value in part.values():
                self.assertTrue(value is None or type(value) in (int, float))
        return payload

    def assert_retained(self):
        self.page.wait_for_selector("#weighted")
        self.assertEqual([s.input_value() for s in self.selects.all()], ["3", "0", "1"])
        saved = self.download()
        self.assertEqual(saved["weights"], [3, 0, 1])
        self.assertEqual(saved["coverage"], 1)
        a, _, c = saved["passages"]
        expected = (3 * a["score"] + c["score"]) / 4
        self.assertAlmostEqual(saved["h_tr"], expected)
        display = f"{expected:+.1%}".replace("-", "−") if expected else "0.0%"
        self.assertEqual(self.page.text_content("#focus"), display)
        return saved

    def assert_invalidated(self):
        self.assertFalse(self.page.is_visible("#result"))
        self.assertFalse(self.page.is_visible("#download"))
        for element in ["#score", "#focus", "#bLoss", "#cLoss", "#passages", "#replay"]:
            self.assertEqual(self.page.text_content(element), "")

    def assert_reset(self, reason):
        self.page.wait_for_selector("#result")
        self.assertIn(reason, self.page.inner_text("#priorityNotice"))
        self.assertFalse(self.page.is_visible("#weighted"))
        self.assertNotIn("weights", self.download())
        self.page.click("#weights")
        self.assertEqual({s.input_value() for s in self.selects.all()}, {"1"})

    def test_remeasure_edit_compare_and_toggle_view(self):
        page = self.open_calculator()
        initial = self.assert_retained()
        page.click("#go")
        self.assertEqual(initial, self.assert_retained())
        page.fill("#prompt", "Cedar Bay leaves.")
        self.assert_invalidated()
        page.click("#go")
        self.assertNotEqual(initial["h_tr"], self.assert_retained()["h_tr"])
        page.click("#baseBox summary")
        page.fill("#baseline", page.input_value("#prompt"))
        self.assert_invalidated()
        page.click("#go")
        saved = self.assert_retained()
        self.assertEqual(saved["comparison"], "alternative")
        self.assertEqual(saved["h_tr"], 0)
        page.click("#weights")
        page.click("#go")
        self.assertEqual(self.selects.count(), 0)
        self.assertEqual(saved, self.download())
        page.click("#weights")
        self.assert_retained()

    def test_output_edit_same_length_clear_and_examples(self):
        page = self.open_calculator()
        prompt = page.input_value("#prompt")
        edited = page.input_value("#output").replace("6", "7")
        page.fill("#output", edited)
        self.assert_invalidated()
        self.assertTrue(page.is_visible("#priorityNotice"))
        page.click("#go")
        self.assert_reset("output changed")
        self.selects.first.select_option("0")
        page.click("#clear")
        self.assert_invalidated()
        for field in ["#prompt", "#output", "#baseline"]:
            self.assertEqual(page.input_value(field), "")
        self.assertFalse(page.is_visible("#priorityNotice"))
        page.fill("#prompt", prompt)
        page.fill("#output", edited)
        page.click("#go")
        self.assertNotIn("weights", self.download())
        page.click("#weights")
        page.select_option("#example", "1")
        self.assertFalse(page.is_visible("#weights"))
        self.assertFalse(page.is_visible("#weighted"))
        self.assertNotIn("h_tr", self.download())

    def test_model_replays_and_export_privacy(self):
        page = self.open_calculator(live=True)
        self.response["passages"][0]["extra"] = "ignored"
        page.select_option("#engine", "model")
        self.assert_invalidated()
        page.click("#go")
        self.assertEqual(self.assert_retained()["h_tr"], 0.75)
        self.assertEqual(set(self.calls[0]), {"prompt", "baseline", "output"})
        options = page.locator("#replay option")
        for mode in options.evaluate_all("xs => xs.map(x => x.value)"):
            page.select_option("#replay", mode)
            self.assertEqual(self.assert_retained()["method"], mode)
            self.assertIn("facts are wrong", page.inner_text("#reading"))
        self.assertEqual(len(self.calls), 2)
        stored = page.evaluate("localStorage.length + sessionStorage.length")
        self.assertEqual(stored, 0)
        page.reload()
        page.select_option("#engine", "text")
        page.select_option("#example", "0")
        self.assertNotIn("weights", self.download())

    def test_identical_output_changed_boundaries_and_merged_units(self):
        page = self.open_calculator(live=True)
        parts = self.response["passages"]
        # Move just one space across a boundary without changing the unit count.
        first, second = parts[:2]
        second["text"] = first["text"][-1] + second["text"]
        first["text"] = first["text"][:-1]
        page.select_option("#replay", "model")
        self.assert_reset("boundaries changed")
        self.selects.first.select_option("0")
        first["text"] += parts.pop(1)["text"]
        page.click("#go")
        self.assert_reset("boundaries changed")
        self.assertEqual(self.selects.count(), 2)

    def test_failed_validation_model_error_and_retry(self):
        page = self.open_calculator(live=True)
        prompt = page.input_value("#prompt")
        page.fill("#prompt", "ab")
        page.click("#go")
        self.assert_invalidated()
        self.assertIn("at least 3", page.inner_text("#status"))
        page.fill("#prompt", prompt)
        page.select_option("#engine", "model")
        valid = self.response
        for bad in [
            {"error": "Check context length."},
            dict(valid, score=None),
            dict(valid, baseline_nats=1e-8),
            dict(valid, passages=valid["passages"][1:]),
        ]:
            self.response = bad
            page.click("#go")
            page.wait_for_selector("#status")
            self.assert_invalidated()
        self.response = valid
        page.click("#go")
        self.assert_retained()
        self.assertFalse(page.is_visible("#status"))

    def test_unavailable_passage_and_zero_weight(self):
        page = self.open_calculator(live=True)
        self.response["passages"][0].update(score=None, baseline_nats=0)
        page.select_option("#replay", "model")
        page.wait_for_selector("#weighted")
        self.assertEqual(page.text_content("#focus"), "n/a")
        self.assertEqual(self.download()["coverage"], 0.25)
        for select in self.selects.all():
            select.select_option("0")
        page.click("#go")
        saved = self.download()
        self.assertIsNone(saved["h_tr"])
        self.assertEqual(saved["coverage"], 0)
        self.assertEqual(saved["weights"], [0, 0, 0])
        self.assertIn("at least one", page.inner_text("#tips"))

    def test_late_model_response_cannot_replace_new_measurement(self):
        page = self.open_calculator(live=True)
        # Simulate a scorer that completes even after cancellation.
        page.evaluate("""() => {
          window.fetch = () => new Promise(resolve => {
            window.finish = data => resolve({ok: true, json: async () => data});
          });
        }""")
        page.select_option("#replay", "model")
        self.assert_invalidated()
        self.assertTrue(page.is_disabled("#go"))
        page.fill("#prompt", "Another prompt")
        page.click("#go")
        fresh = self.assert_retained()
        page.evaluate("data => window.finish(data)", self.response)
        self.assertEqual(self.assert_retained(), fresh)

    def test_field_report_limits_sampling_errors_to_original_scores(self):
        from contributionbench.core import analyze
        from contributionbench.report import render_html

        self.errors = []
        page = self.browser.new_page()
        self.addCleanup(page.close)
        page.on("pageerror", lambda error: self.errors.append(str(error)))

        def report(samples):
            result = analyze(
                list("abc"),
                {"x": 1, "y": 0},
                lambda m: [m == "111", m[0] == "1"],
                mode="utility",
                method="sample",
                samples=samples,
            )
            page.set_content(render_html(result))

        report(3)
        self.assertIn("Sampled Shapley", page.inner_text("#method"))
        self.assertEqual(page.locator("#ranks small").count(), 6)
        self.assertEqual(page.locator("#ranks td:nth-child(3) small").count(), 0)
        before = sorted(page.locator("#ranks small").all_text_contents())
        self.assertTrue(any(x != "SE 0.0000" for x in before))
        page.locator("#controls input[type=checkbox]").last.check()
        self.assertEqual(
            sorted(page.locator("#ranks small").all_text_contents()), before
        )
        page.goto("about:blank")
        report(128)
        self.assertIn("Exact Shapley", page.inner_text("#method"))
        self.assertIn("covered all combinations", page.inner_text("#method"))
        self.assertEqual(page.locator("#ranks small").count(), 0)
