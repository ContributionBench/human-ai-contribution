"""Check recorded and custom decision measurements in a network-free browser."""

import os
import unittest
from pathlib import Path

from contributionbench import decision_htr

try:
    from playwright.sync_api import Error, sync_playwright
except ImportError:
    sync_playwright = None


@unittest.skipUnless(sync_playwright, "Install Playwright to run browser checks")
class ExplorerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime = sync_playwright().start()
        cls.addClassCleanup(runtime.stop)
        try:
            cls.b = runtime.chromium.launch(
                executable_path=os.environ.get("CHROMIUM_EXECUTABLE")
            )
        except Error as e:
            if "Executable doesn't exist" in str(e):
                raise unittest.SkipTest("Install Chromium") from e
            raise
        cls.addClassCleanup(cls.b.close)
        cls.html = Path("docs/decisions.html").read_text(encoding="utf8")

    def setUp(self):
        self.errors = []
        self.p = self.b.new_page()
        self.addCleanup(self.p.close)
        self.p.set_default_timeout(3000)
        self.p.on("request", lambda r: self.errors.append(r.url))
        self.p.on("pageerror", lambda e: self.errors.append(str(e)))
        self.p.set_content(self.html)

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def test_adjacent_probabilities_preserve_direction(self):
        for a, b in ((0.1, 0.10000000000000002), (0.10000000000000002, 0.1)):
            values = self.p.evaluate("r => score(r)", [a, b, a, b])
            self.assertGreater(values["htr"] * (b - a), 0)

    def test_each_measurement_matches_python(self):
        rows = self.p.evaluate("""() => rows.flatMap(c => c.records.slice(1).flatMap(r =>
          Object.keys(r.writers).map(m=>{
            const a=c.records[0].writers[m].p,b=r.writers[m].p;
            return [a,b,score([a[0],b[0],a[1],b[1]])];
          })))""")
        self.assertEqual(len(rows), 640)
        for a, b, v in rows:
            r = decision_htr(a, b)
            if r["shift"] is None:
                self.assertIsNone(v["delta"])
                self.assertIsNone(v["htr"])
            else:
                self.assertAlmostEqual(v["delta"], r["shift"])
                self.assertAlmostEqual(v["htr"], r["htr"])
                self.assertEqual(v["conflict"], r["opposite_directions"])

    def test_switch_world_and_correct_inputs(self):
        p = self.p
        p.set_viewport_size({"width": 320, "height": 760})
        for f in (
            "invoice",
            "rota",
            "restock",
            "ballot",
            "service",
            "series",
            "transfer",
            "seating",
        ):
            p.select_option("#family", f)
            self.assertEqual(p.locator("#case option").count(), 20)
            p.click("#one")
            initial = p.inner_text("#truth")
            p.click("#two")
            self.assertNotEqual(initial, p.inner_text("#truth"))
        p.select_option("#model", "gpt-6-luna")
        p.click("#next")
        self.assertEqual(p.locator("#case option:checked").inner_text(), "seating-02")
        p.click("#own")
        original = p.inner_text("#computed")
        for i, s in enumerate(["20", "80", "40", "60"]):
            p.fill(f"#p{i}", s)
        self.assertIn("+40.0 pp", p.inner_text("#computed"))
        p.fill("#p3", "10")
        self.assertIn("Opposite directions", p.inner_text("#computed"))
        p.fill("#p3", "101")
        self.assertIn("Enter four", p.inner_text("#computed"))
        p.click("#reset")
        self.assertEqual(p.inner_text("#computed"), original)
        self.assertLessEqual(p.evaluate("document.body.scrollWidth"), 320)

    def test_link_selects_record_and_restores_citations(self):
        p = self.p
        p.evaluate("""() => {location.hash='#series-13/2/gpt-6-luna';openExample()}""")
        self.assertEqual(p.inner_text("#case option:checked"), "series-13")
        self.assertEqual(p.input_value("#model"), "gpt-6-luna")
        self.assertEqual(p.get_attribute("#two", "aria-pressed"), "true")
        p.click("#evidence summary")
        self.assertIn("Astra voted", p.inner_text("#updatedVotes"))
        self.assertEqual(p.inner_text("#sources li:last-child"), p.inner_text("#edit"))
        self.assertEqual(p.get_attribute("#link", "href"), "#series-13/2/gpt-6-luna")
        p.click("#one")
        self.assertEqual(p.get_attribute("#link", "href"), "#series-13/1/gpt-6-luna")

    def test_residual_bound_recovers_missing_labels_and_links_use_original(self):
        p = self.p
        p.set_viewport_size({"width": 481, "height": 760})
        p.evaluate("location.hash='#invoice-04/2/gpt-6.1-terra'")
        p.wait_for_function("el('link').hash===location.hash")
        self.assertFalse(p.is_checked("#residual"))
        self.assertEqual(p.inner_text("#delta"), "Unavailable")
        recorded = [p.inner_text("#" + k) for k in ("real", "updatedVotes", "truth")]
        p.click("#own")
        self.assertEqual(p.input_value("#p1"), "")
        p.locator("#residual").press("Space")
        self.assertEqual(p.input_value("#p1"), "1")
        self.assertEqual(p.inner_text("#delta"), "−77.3 pp")
        self.assertIn("−77.3 pp", p.inner_text("#computed"))
        self.assertEqual(
            recorded, [p.inner_text("#" + k) for k in ("real", "updatedVotes", "truth")]
        )
        self.assertTrue(
            p.evaluate("ids.every(k=>el(k).scrollWidth<=el(k).clientWidth+1)")
        )
        p.click("#evidence summary")
        p.click("#link")
        self.assertFalse(p.is_checked("#residual"))
        self.assertEqual(p.inner_text("#delta"), "Unavailable")
        p.check("#residual")
        p.evaluate("location.hash='#invoice-20/1/gpt-6.1-terra'")
        p.wait_for_function("el('link').hash===location.hash")
        self.assertFalse(p.is_checked("#residual"))
        self.assertEqual(p.inner_text("#delta"), "0.0 pp")

        # The optional bound can only replace a missing observation with the floor.
        pairs = p.evaluate("""() => rows.flatMap(c => c.records.slice(1).flatMap(r =>
            Object.keys(r.writers).map(m => [c.records[0].writers[m],r.writers[m]])))""")
        counts = {"p": 0, "refined": 0}
        for before, after in pairs:
            for record in (before, after):
                for old, new in zip(record["p"], record["refined"], strict=True):
                    if old != new:
                        self.assertIsNone(old)
                        self.assertEqual(new, 0.01)
            for key in counts:
                result = decision_htr(before[key], after[key])
                counts[key] += result["htr"] is not None
        self.assertEqual(counts, {"p": 507, "refined": 583})
