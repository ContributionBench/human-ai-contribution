"""Optional Chromium interactions with a fully offline suite report."""

import os
import unittest

from contributionbench.suite_report import render_suite

if __package__:
    from .test_suite_report import sample
else:
    from test_suite_report import sample

try:
    from playwright.sync_api import Error, sync_playwright
except ImportError:
    sync_playwright = None


@unittest.skipUnless(sync_playwright, "Install Playwright to run the browser checks")
class SuiteBrowserTests(unittest.TestCase):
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

    def setUp(self):
        self.page = self.browser.new_page()
        self.addCleanup(self.page.close)
        self.page.set_default_timeout(3000)
        self.errors = []
        self.page.on("pageerror", lambda err: self.errors.append(str(err)))
        self.page.on("request", lambda request: self.errors.append(request.url))
        self.page.route("**/*", lambda route: route.abort())

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def test_lost_check_and_variant_inspection(self):
        p = self.page
        p.set_content(render_suite(sample()))
        self.assertEqual(p.text_content("#status"), "rejected")
        self.assertIn("route (repeat 2)", p.inner_text("#detail"))
        self.assertIn("track (repeat 2)", p.inner_text("#detail"))
        p.select_option("#filter", "protected")
        self.assertEqual(p.locator("#rows button").count(), 1)
        p.select_option("#split", "dev")
        self.assertTrue(p.is_visible("#empty"))
        p.click("#clear")
        p.fill("#search", "DEV1")
        self.assertIn("dev1", p.inner_text("#rows"))
        p.click("#variants")
        self.assertEqual(p.locator("#rows button").count(), 4)
        p.select_option("#filter", "interaction")
        self.assertIn("Each cut passed alone", p.inner_text("#detail"))
        self.assertIn("Untested", p.inner_text("#detail"))
        p.click("#clear")
        p.fill("#search", "example")
        self.assertEqual(p.locator("#rows button").count(), 2)
        last = p.locator("#rows button").last
        last.press("Enter")
        self.assertEqual(last.get_attribute("aria-expanded"), "true")
        self.assertIn("dev0 / route", p.inner_text("#detail"))
        last.press("Space")
        self.assertFalse(p.is_visible("#detail"))
        self.assertEqual(p.text_content("#status"), "rejected")

    def test_mobile_paging_and_inert_labels(self):
        p = self.page
        p.set_viewport_size({"width": 320, "height": 720})
        result = sample("verified", verify_count=10)
        result["model"] = "</script><img src=x onerror=alert(1)>"
        result["verify"]["cases"][0]["id"] = "x" * 64
        p.set_content(render_suite(result))
        self.assertEqual(p.text_content("#model").split("  ·")[0], result["model"])
        self.assertEqual(p.locator("img").count(), 0)
        self.assertEqual(p.locator("#rows button").count(), 8)
        for action in [None, "#next", "#prev", "#variants"]:
            if action:
                p.click(action)
            self.assertTrue(
                p.evaluate("document.documentElement.scrollWidth <= innerWidth")
            )
            if action == "#next":
                self.assertEqual(p.locator("#rows button").count(), 2)
                self.assertTrue(p.is_disabled("#next"))
        self.assertEqual(p.text_content("#status"), "verified")

    def test_large_cost_exact_count(self):
        result = sample("verified")
        result.update(full_cost=2**63 - 1, selected_cost=2**63 - 2)
        self.page.set_content(render_suite(result))
        self.assertIn("9,223,372,036,854,775,807", self.page.text_content("#before"))
        self.assertIn("9,223,372,036,854,775,806", self.page.text_content("#after"))

    def test_unchanged(self):
        p = self.page
        p.set_content(render_suite(sample("unchanged", verify_count=1)))
        self.assertIn("original prompt was selected", p.text_content("#title"))
        self.assertIn("No interval", p.text_content("#verify"))
        p.click("#variants")
        self.assertIn("Original, selected", p.text_content("#rows"))
