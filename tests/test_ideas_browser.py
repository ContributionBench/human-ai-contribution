"""Exercise the self-contained Idea Lab and its private, text-only review flow."""

import json
import os
import unittest

from contributionbench.idea_lab import ideas_html
from contributionbench.ideas import plan_ideas, trace_ideas
from contributionbench.uptake import plan_uptake, trace_uptake

try:
    from playwright.sync_api import Error, sync_playwright
except ImportError:
    sync_playwright = None


@unittest.skipUnless(sync_playwright, "Install Playwright to run the browser checks")
class IdeaBrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine = sync_playwright().start()
        cls.addClassCleanup(engine.stop)
        binary = os.environ.get("CHROMIUM_EXECUTABLE")
        try:
            cls.browser = engine.chromium.launch(executable_path=binary)
        except Error as error:
            if not binary and "Executable doesn't exist" in str(error):
                raise unittest.SkipTest("Install Playwright Chromium") from error
            raise
        cls.addClassCleanup(cls.browser.close)
        cls.html = ideas_html()

    def setUp(self):
        self.page = p = self.browser.new_page()
        self.addCleanup(p.close)
        p.set_default_timeout(4000)
        self.errors = []
        p.on("pageerror", lambda err: self.errors.append(str(err)))
        p.on("request", lambda req: self.errors.append(req.url))
        p.on(
            "console",
            lambda msg: self.errors.append(msg.text) if msg.type == "error" else None,
        )
        p.route("**/*", lambda route: route.abort())
        p.set_content(self.html)

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def upload(self, data):
        self.page.set_input_files(
            "#file",
            {"name": "report.json", "mimeType": "application/json", "buffer": data},
        )

    def test_claims_controls_and_local_comparison(self):
        p = self.page
        case = p.evaluate("DATA.cases[0]")
        self.assertEqual(p.input_value("#model"), "gpt-6.3-astra")
        self.assertEqual(p.inner_text("#verdict"), "Supported")
        self.assertEqual(p.locator("#claims button").count(), 3)
        p.locator("#claims button").nth(1).press("Space")
        self.assertEqual(p.inner_text("#verdict"), "Contradicted")
        self.assertEqual(p.text_content("#answer"), case["claims"][1]["text"])
        self.assertIn("Contradicted", p.inner_text("#key"))
        self.assertEqual(
            p.locator('#scoreRows [aria-pressed="true"] span').first.inner_text(),
            "Reversal",
        )
        p.locator("#scoreRows button").nth(2).press("Enter")
        self.assertEqual(p.text_content("#answer"), case["claims"][2]["text"])
        self.assertIn("Untraced", p.inner_text("#key"))
        p.click("#probability summary")
        self.assertIn("Qwen3-0.6B", p.inner_text("#probability"))
        local = p.inner_text("#probability")
        p.select_option("#model", index=1)
        self.assertEqual(local, p.inner_text("#probability"))
        self.assertEqual(p.text_content("#answer"), case["claims"][2]["text"])
        p.click("#compareModels")
        self.assertIn(case["claims"][2]["text"], p.inner_text("#compareText"))
        self.assertEqual(p.locator("#modelRows button").count(), len(case["evidence"]))
        p.locator("#modelRows button").last.press("Enter")
        self.assertTrue(p.is_hidden("#modelDialog"))
        self.assertEqual(p.input_value("#model"), p.evaluate("DATA.models.at(-1)"))
        self.assertEqual(p.text_content("#answer"), case["claims"][2]["text"])
        p.click("#how")
        self.assertTrue(p.is_visible("#help"))
        p.keyboard.press("Escape")
        self.assertTrue(p.is_hidden("#help"))

    def test_all_recorded_models_and_variants_match_visible_evidence(self):
        # Run the cross-product in the page to avoid hundreds of browser round trips.
        p = self.page
        data = p.evaluate("DATA")
        shown = p.evaluate("""() => {
            const get = s => document.querySelector(s);
            const nodes = s => Array.from(document.querySelectorAll(s));
            const pick = (s, i) => {
                get(s).selectedIndex = i;
                get(s).dispatchEvent(new Event("change"));
            };
            const inspect = (s, read) => nodes(s).map(b => { b.click(); return read(); });
            return nodes("#scenario option").map((_, i) => {
                pick("#scenario", i);
                return nodes("#model option").map((option, j) => {
                    pick("#model", j);
                    return {
                        model: option.value,
                        claims: inspect("#claims button", () => [
                            get("#answer").textContent,
                            get("#verdict").textContent.toLowerCase(),
                            nodes("#sources mark").map(m => m.textContent)
                        ]),
                        arms: inspect("#arms button", () => [
                            get("#variant").textContent,
                            get("#question").textContent,
                            get("#choices .picked .index")?.textContent ?? null
                        ]),
                        tally: get("#tally").textContent
                    };
                });
            });
        }""")
        self.assertEqual(len(shown), len(data["cases"]))
        for case, models in zip(data["cases"], shown):
            self.assertEqual([m["model"] for m in models], data["models"])
            for row in models:
                model = row["model"]
                expected = []
                for c, v in zip(case["claims"], case["evidence"][model]):
                    cites = [case["sources"][i - 1] for i in v["sources"]]
                    expected.append([c["text"], v["status"], cites])
                self.assertEqual(row["claims"], expected)
                decisions = []
                correct = 0
                for arm in case["arms"]:
                    reply = arm["replies"][model]
                    correct += int(reply == arm["expected"])
                    choice = reply if reply in case["choices"] else None
                    decisions.append([arm["text"], case["question"], choice])
                self.assertEqual(row["arms"], decisions)
                self.assertEqual(len(decisions), 5)
                self.assertIn(f"{correct}/5", row["tally"])

    def test_manual_review_matches_python_and_round_trips(self):
        p = self.page
        prompt = "Dr. Jin received $3.50. The ticket was paid. 火车票已付款。"
        answer = "The ticket is paid. The fare is unpaid. It is late. It is blue."
        first = "1 A 2,3\n2 B 2\n3 C -\n4 D -"
        second = "1 R 3,2\n2 S 2\n3 P -\n4 Q -"
        requests = plan_ideas(prompt, answer)
        replies = iter([first, second])
        expected = trace_ideas(prompt, answer, lambda _: next(replies))
        p.evaluate("""() => {
            Object.defineProperty(navigator, 'clipboard', {
                value: {writeText: async text => {window.copied = text}}
            });
        }""")
        p.click("#own")
        p.fill("#prompt", prompt)
        p.fill("#draft", answer)
        p.click("#next")
        self.assertIsNone(p.evaluate("window.copied"))
        for i, reply in enumerate([first, second]):
            self.assertEqual(p.input_value("#request"), requests[i])
            p.click("#copy")
            self.assertEqual(p.evaluate("window.copied"), requests[i])
            p.fill("#reply", reply)
            p.click("#next")
        self.assertTrue(p.is_visible("#report"))
        self.assertEqual(p.locator("#reportSources mark").count(), 2)
        self.assertEqual(p.locator("#claimList button").count(), 4)
        for status in expected["counts"]:
            p.click(f'[data-filter="{status}"]')
            self.assertEqual(p.inner_text("#reportTitle").lower(), status)
            self.assertEqual(p.locator("#claimList button").count(), 1)
        self.assertIn("unresolved", p.inner_text("#reason"))
        with p.expect_download() as action:
            p.click("#save")
        blob = action.value.path().read_bytes()
        self.assertEqual(json.loads(blob), expected)
        p.click("#clear")
        self.assertNotIn("Dr. Jin", p.text_content("#report"))
        for name in ("prompt", "draft", "request", "reply"):
            self.assertEqual(p.input_value("#" + name), "")
        p.click("#import")
        self.upload(blob)
        p.wait_for_selector("#report")
        self.assertEqual(p.inner_text("#reportTitle"), "Supported")
        self.assertEqual(p.locator("#reportSources mark").count(), 2)

    def test_private_import_null_votes_html_and_bad_files(self):
        p = self.page
        markup = '</script><img src="private" onerror="alert(1)">'
        replies = iter(["1 A 1", "1 R 1\n2 P -"])
        result = trace_ideas(markup, [markup, "Unknown"], lambda _: next(replies))
        result.update(model="saved", usage={"requests": 2})
        original = json.dumps(result)
        p.click("#import")
        self.upload(original.encode("utf-8-sig"))
        p.wait_for_selector("#report")
        self.assertEqual(p.inner_text("#reportSources mark"), markup)
        self.assertEqual(p.locator("#report img").count(), 0)
        p.click('[data-filter="unresolved"]')
        self.assertIn("missing or invalid", p.inner_text("#reason"))
        self.assertIn("Invalid or missing", p.inner_text("#votes"))
        self.assertFalse(p.is_enabled('[data-filter="contradicted"]'))
        result["claims"][0]["sources"] = [999]
        for bad in (
            b"\xff",
            b"{}",
            b"x" * (2 * 1024 * 1024 + 1),
            json.dumps(result).encode(),
            original.replace('"supported": 1', '"supported": 64').encode(),
            original.replace(
                '"status": "supported"', '"status": "constructor"'
            ).encode(),
        ):
            p.click("#import")
            self.upload(bad)
            p.wait_for_selector("#fileError:visible")
            p.keyboard.press("Escape")
            self.assertEqual(p.inner_text("#reportTitle"), "Unresolved")
            self.assertEqual(p.inner_text("#reportSources p"), markup)

    def test_back_edit_invalidates_replies_and_copy_fallback(self):
        p = self.page
        p.evaluate("Object.defineProperty(navigator, 'clipboard', {value:null})")
        p.click("#own")
        p.click("#next")
        self.assertIn("prompt", p.inner_text("#manualError"))
        p.fill("#prompt", "A ticket was paid.")
        p.fill("#draft", "A claim. " * 9)
        p.click("#next")
        self.assertIn("eight", p.inner_text("#manualError"))
        p.fill("#draft", "A ticket was paid.")
        p.click("#next")
        p.click("#copy")
        self.assertIn("selected", p.inner_text("#copyStatus"))
        p.click("#next")
        self.assertIn("reply", p.inner_text("#manualError"))
        p.fill("#reply", "1 A 1")
        p.click("#next")
        p.fill("#reply", "1 R 1")
        p.click("#back")
        self.assertEqual(p.input_value("#reply"), "1 A 1")
        p.click("#back")
        p.fill("#draft", "Another claim.")
        p.click("#next")
        self.assertEqual(p.input_value("#reply"), "")
        p.fill("#reply", "1 C -")
        p.click("#next")
        self.assertEqual(p.input_value("#reply"), "")
        p.keyboard.press("Escape")
        p.click("#own")
        self.assertEqual(p.input_value("#draft"), "")
        self.assertEqual(p.input_value("#request"), "")

    def test_uptake_keeps_weights_references_and_original_file(self):
        p = self.page
        goals = [
            {"id": "fare", "text": "The fare was paid.", "weight": 4},
            {"id": "meal", "text": "The meal is free.", "weight": 2},
            {"id": "seat", "text": "The seat is blue."},
            {"id": "time", "text": "It is noon.", "weight": 3},
        ]
        votes = iter(["1 A 1\n2 B 2\n3 C -\n4 D -", "1 R 1\n2 S 2\n3 P -\n4 Q -"])
        data = trace_uptake(
            goals, "The fare was paid. The meal costs $3.", lambda _: next(votes)
        )
        data.update(model="example", usage={"requests": 2})
        blob = json.dumps(data, indent=2).encode("utf-8-sig")
        p.click("#import")
        self.upload(blob)
        p.wait_for_selector("#coverage")
        self.assertIn("requested ideas", p.inner_text("#reportHeading"))
        self.assertIn("40.0%", p.inner_text("#kept"))
        self.assertIn("70.0%", p.inner_text("#bounds"))
        self.assertEqual(p.inner_text("#reportTitle"), "Kept")
        self.assertIn("Weight 4", p.text_content("#claimID"))
        for label in ("Untraced", "Uncertain", "Reversed"):
            p.locator("#filter button", has_text=label).click()
            self.assertEqual(p.inner_text("#reportTitle"), label)
        self.assertEqual(p.inner_text("#reportSources mark"), "The meal costs $3.")
        self.assertIn("Reversed · Passage 2", p.inner_text("#votes"))
        with p.expect_download() as download:
            p.click("#save")
        self.assertEqual(download.value.path().read_bytes(), blob)
        for bad in (
            {**data, "sensitivity": [0.4, 0.4]},
            {**data, "supported_share": 0.9},
            {**data, "ideas": [{**goals[0], "weight": -1}]},
            {**data, "claims": []},
        ):
            p.click("#import")
            self.upload(json.dumps(bad).encode())
            p.wait_for_selector("#fileError:visible")
            p.keyboard.press("Escape")
            self.assertEqual(p.inner_text("#reportTitle"), "Reversed")

    def test_checklist_uses_draft_as_evidence_and_equal_weights(self):
        p = self.page
        goals = [
            {"id": "idea1", "text": "Mina left at noon."},
            {"id": "idea2", "text": "She brought a key."},
            {"id": "idea3", "text": "The gate was green."},
        ]
        draft = "Mina set off at noon. She left the key behind."
        votes = ["1 A 1\n2 B 2\n3 C -", "1 R 1\n2 S 2\n3 P -"]
        requests = plan_uptake(goals, draft)
        replies = iter(votes)
        expected = trace_uptake(goals, draft, lambda _: next(replies))
        p.click("#own")
        p.fill("#prompt", "Separate private prompt.")
        p.click("#checklist")
        self.assertEqual(p.input_value("#prompt"), "")
        self.assertIn("equally", p.inner_text("#purpose"))
        p.fill("#prompt", draft)
        p.fill("#draft", "Example.\n  Example. ")
        p.click("#next")
        self.assertIn("repeated", p.inner_text("#manualError"))
        p.fill("#draft", "  " + "\n\n".join(i["text"] for i in goals) + "  ")
        p.click("#trace")
        self.assertEqual(p.input_value("#prompt"), "Separate private prompt.")
        p.click("#checklist")
        p.click("#next")
        for request, vote in zip(requests, votes):
            self.assertEqual(p.input_value("#request"), request)
            p.fill("#reply", vote)
            p.click("#next")
        p.wait_for_selector("#coverage")
        self.assertIn("33.3%", p.inner_text("#kept"))
        self.assertEqual(p.inner_text("#sourceHeading"), "Draft passages")
        self.assertIn("Mina set off", p.inner_text("#reportSources mark"))
        with p.expect_download() as download:
            p.click("#save")
        self.assertEqual(json.loads(download.value.path().read_bytes()), expected)
        p.click("#own")
        self.assertEqual(p.input_value("#prompt"), "")
        p.click("#checklist")
        self.assertEqual(p.input_value("#draft"), "")

    def test_mobile_layout_and_dialogs(self):
        p = self.page
        for width in (320, 390, 768, 860, 1280):
            p.set_viewport_size({"width": width, "height": 720})
            p.select_option("#scenario", index=3)
            p.select_option("#model", index=1)
            p.locator("#claims button").nth(1).click()
            p.click('[data-arm="changed"]')
            self.assertTrue(
                p.evaluate("document.documentElement.scrollWidth <= innerWidth")
            )
            for action in ("#how", "#import", "#compareModels", "#own"):
                p.click(action)
                if action == "#own":
                    p.fill("#prompt", "The ticket was paid.")
                    p.fill("#draft", "The fare was paid.")
                    p.click("#next")
                dialog = p.locator("dialog[open]")
                self.assertTrue(dialog.evaluate("d => d.scrollWidth <= d.clientWidth"))
                dialog.locator(".close").click()
