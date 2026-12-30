"""Exercise the self-contained Idea Lab and its private, text-only review flow."""

import json
import os
import re
import unittest
from pathlib import Path

from contributionbench.calculator import calculator_html
from contributionbench.idea_lab import ideas_html
from contributionbench.ideas import plan_ideas, trace_ideas
from contributionbench.providers import PROVIDERS, client_for
from contributionbench.uptake import plan_uptake, trace_uptake
from examples.ideas.writing import stories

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

    def test_same_claim_changes_with_the_record(self):
        from examples.claim_pairs import triples

        p = self.page
        p.set_viewport_size({"width": 320, "height": 770})
        p.locator("#matched summary").press("Enter")
        seen = set()
        for variation in ("assignment", "threshold", "reading"):
            p.select_option("#recordVariation", variation)
            buttons = p.locator("#recordOptions button")
            self.assertEqual(buttons.count(), 3)
            for index, world in enumerate(next(triples("dev", variation=variation))):
                self.assertEqual(p.text_content("#fixedClaim"), world["claim"])
                source = world["prompt"]
                seen.add(source)
                office = source.split("Mika to ")[1].split()[0]
                cutoff = source.split("at most ")[1].split(",")[0]
                line = source.split(f"At {office} ")[1].split(".")[0]
                a, b, c = map(int, re.findall(r"\d+", line))
                choice = buttons.nth(index)
                choice.press("Enter")
                self.assertEqual(choice.get_attribute("aria-pressed"), "true")
                self.assertEqual(
                    p.text_content("#pairResult strong"),
                    world["status"].capitalize() + ".",
                )
                self.assertEqual(
                    p.text_content("#pairFacts"), f"{office} office · Cutoff {cutoff}"
                )
                self.assertIn(
                    f"{a} + {b} = {a + b} or {a} + {c} = {a + c}.",
                    p.text_content("#pairMath"),
                )
                self.assertLessEqual(p.evaluate("document.body.scrollWidth"), 320)
        self.assertEqual(len(seen), 7)

    def test_offline_header_resources_remain_visible_and_private(self):
        p = self.page
        repo = "https://github.com/ContributionBench/human-ai-contribution"
        site = "https://contributionbench.github.io/human-ai-contribution"
        for demo, guide in [("calculator", "idea-lab"), ("ideas", "calculator")]:
            if guide == "calculator":
                p.goto("about:blank")
                p.set_content(calculator_html())
            links = p.locator("header .resources a")
            self.assertEqual(
                links.evaluate_all("nodes => nodes.map(a => a.href)"),
                [f"{site}/{demo}.html", f"{repo}/blob/v0.4.3/docs/{guide}.md", repo],
            )
            for link in links.all():
                self.assertEqual(link.get_attribute("target"), "_blank")
                self.assertIn("new tab", link.get_attribute("aria-label"))
                rel = link.get_attribute("rel").split()
                self.assertTrue({"noreferrer", "noopener"}.issubset(rel))
            for width in (320, 768, 1280):
                p.set_viewport_size({"width": width, "height": 720})
                self.assertEqual(p.locator("header .resources a:visible").count(), 3)
                self.assertTrue(
                    p.evaluate("document.documentElement.scrollWidth <= innerWidth")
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
        link = p.locator("#decisionLink")
        self.assertIn("online", link.inner_text())
        self.assertEqual(
            link.get_attribute("href"),
            "https://contributionbench.github.io/human-ai-contribution/decisions.html",
        )
        self.assertEqual(link.get_attribute("target"), "_blank")
        self.assertIn("noreferrer", link.get_attribute("rel").split())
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

    def test_shared_draft_and_corrections_match_every_recorded_branch(self):
        p = self.page
        self.assertTrue(p.is_hidden("#historyRows"))
        path = (
            Path(__file__).resolve().parents[1]
            / "contributionbench/fixtures/corrections.json"
        )
        records = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(len(records), 2 * len(p.evaluate("DATA.models")))
        self.assertEqual(p.evaluate("CORRECTIONS"), records)
        p.locator("#historyDemo summary").press("Enter")
        for item in records:
            kind = item["kind"]
            width = 320 if kind == "update" else 1250
            p.set_viewport_size({"width": width, "height": 740})
            button = p.locator(f'[data-correction="{kind}"]')
            button.press("Space")
            p.select_option("#model", value=item["model"])
            self.assertEqual(button.get_attribute("aria-pressed"), "true")
            self.assertIn(item["model"], p.inner_text("#historyModel"))
            prompts = {row["id"]: row["text"] for row in item["events"]}
            self.assertEqual(p.text_content("#historyBrief"), prompts["brief"])
            self.assertEqual(p.text_content("#historyEdit"), prompts["edit"])
            self.assertEqual(p.text_content("#historyRule"), prompts["gate"])
            after, before = item["with_edit"], item["without_edit"]
            self.assertEqual(before[0], after[0])
            self.assertTrue(p.inner_text("#historyDraft").startswith(after[0]))
            self.assertEqual(
                p.locator("#historyRows td b").all_text_contents(),
                after[1:] + before[1:],
            )
            self.assertEqual(
                p.locator("#historyRows td span").all_text_contents(),
                ["Expected " + letter for letter in item["full"] + item["omitted"]],
            )
            first = "without" if item["omitted_first"] else "with"
            self.assertIn(
                first + " the correction first", p.inner_text("#historyOrder")
            )
            self.assertTrue(
                p.evaluate("document.documentElement.scrollWidth <= innerWidth")
            )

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

    def test_correct_paste_errors_without_losing_recorded_reviews(self):
        # Reproduce the first Astra writing example using only its saved chats.
        p = self.page
        p.set_viewport_size({"width": 320, "height": 680})
        path = Path(__file__).resolve().parents[1] / "examples/ideas/stories.json"
        key = ["gpt-6.3-astra", "scene-01", "original"]
        rows = json.loads(path.read_text(encoding="utf8"))
        record = {row[3]: row[4] for row in rows if row[:3] == key}
        goals = next(stories())["ideas"]
        first, second = record["review0"], record["review1"]
        p.click("#own")
        p.click("#checklist")
        p.fill("#prompt", record["draft"])
        p.fill("#draft", "\n".join(i["text"] for i in goals))
        p.click("#next")
        request = p.input_value("#request")
        self.assertIn("3 numbered rows", p.inner_text("#replyHint"))
        for bad, expected in (
            ("~~~\n" + first + "\n~~~", "code fences"),
            ("Here is the answer:\n" + first, "Line 1"),
            (first + "\n4 C -", "unexpected item"),
            (second, "chat 1"),
        ):
            p.fill("#reply", bad)
            p.click("#next")
            self.assertIn(expected, p.inner_text("#manualError"))
            self.assertEqual(p.get_attribute("#reply", "aria-invalid"), "true")
            self.assertIn("manualError", p.get_attribute("#reply", "aria-describedby"))
            self.assertEqual(p.evaluate("document.activeElement.id"), "reply")
            self.assertEqual(p.input_value("#request"), request)
            self.assertEqual(p.input_value("#reply"), bad)
            self.assertTrue(p.is_hidden("#keepPartial"))
        p.fill("#reply", first)
        self.assertEqual(p.get_attribute("#reply", "aria-invalid"), "false")
        p.click("#next")
        p.fill("#reply", first)
        p.click("#next")
        self.assertIn("chat 2", p.inner_text("#manualError"))
        self.assertTrue(p.is_hidden("#report"))
        p.click("#back")
        self.assertEqual(p.input_value("#reply"), first)
        p.click("#next")
        self.assertEqual(p.input_value("#reply"), first)
        p.fill("#reply", second)
        p.click("#next")
        self.assertIn("66.7%", p.inner_text("#kept"))
        self.assertTrue(p.is_hidden("#reportWarning"))
        self.assertEqual(p.locator("#reportSources mark").count(), 1)

    def test_partial_results_need_explicit_choice_and_keep_all_items(self):
        p = self.page
        draft = "The fare is paid. The ticket is blue."
        ideas = [
            {"id": "idea1", "text": "The fare is paid."},
            {"id": "idea2", "text": "The ticket is blue."},
        ]
        p.click("#own")
        p.click("#checklist")
        p.fill("#prompt", draft)
        p.fill("#draft", "\n".join(i["text"] for i in ideas))
        p.click("#next")
        for suffix, expected in (
            ("2 A 3", "does not exist"),
            ("2 B 2,2", "more than once"),
            ("2 A -", "requires a citation"),
            ("2 C 1", "requires a dash"),
            ("2 A 2\n2 A 2", "appears more than once"),
            ("", "Missing item 2"),
        ):
            p.fill("#reply", "1 A 1\n" + suffix)
            self.assertTrue(p.is_hidden("#keepPartial"))
            p.click("#next")
            self.assertIn(expected, p.inner_text("#manualError"))
            self.assertIn("uncertain", p.inner_text("#manualError"))
            self.assertEqual(p.inner_text("#keepPartial"), "Keep 1 of 2 rows")
        p.locator("#keepPartial").press("Enter")
        self.assertTrue(p.is_hidden("#keepPartial"))
        p.fill("#reply", "1 R 1\n2 R 2")
        p.click("#next")
        self.assertIn("1 of 2 ideas", p.inner_text("#reportWarning"))
        self.assertIn("50.0%", p.inner_text("#kept"))
        self.assertIn("100.0%", p.inner_text("#bounds"))
        p.click('[data-filter="unresolved"]')
        self.assertIn("Invalid or missing", p.inner_text("#votes"))
        with p.expect_download() as event:
            p.click("#save")
        replies = iter(["1 A 1\n", "1 R 1\n2 R 2"])
        expected = trace_uptake(ideas, draft, lambda _: next(replies))
        self.assertEqual(json.loads(event.value.path().read_bytes()), expected)
        p.click("#clear")
        self.assertEqual(p.text_content("#reportWarning"), "")

        # A completely invalid imported review must not read like a 0% verdict.
        replies = iter(["Invalid", "1 R 1\n2 R 2"])
        data = trace_uptake(ideas, draft, lambda _: next(replies))
        p.click("#import")
        self.upload(json.dumps(data).encode())
        p.wait_for_selector("#coverage")
        self.assertIn("No complete review pairs", p.inner_text("#kept"))
        self.assertIn("2 of 2 ideas", p.inner_text("#reportWarning"))

    def test_numbered_lists_and_legacy_report_citations(self):
        p = self.page
        draft = "1. First.\n2. Second."
        items = "\n".join(f"{n}. 周一上课。" for n in range(1, 6))
        plan = p.evaluate("([s, a]) => planManual(s, a)", [draft, items])
        self.assertEqual(plan["requests"], plan_ideas(draft, items))
        self.assertEqual(len(plan["claims"]), 5)
        self.assertEqual(len(plan["sources"]), 2)
        legacy = p.evaluate(
            """s => {
              const plan = planChecklist(s, 'First.');
              plan.sources = ['1. ', 'First.\\n', '2. ', 'Second.'].map((text, i) => ({id:i+1, text}));
              return reviewChecklist(plan, '1 A 2', '1 R 2');
            }""", draft,
        )
        for key in ("review_status", "valid_pairs", "invalid_pairs"):
            legacy.pop(key)
        restored = p.evaluate("d => normalizeReport(d)", legacy)
        self.assertEqual(restored["sources"], legacy["passages"])
        self.assertEqual(restored["claims"][0]["sources"], [2])
        legacy["passages"][0]["text"] = "1."
        legacy["passages"][1]["text"] = " First.\n"
        with self.assertRaisesRegex(Error, "Invalid report"):
            p.evaluate("d => normalizeReport(d)", legacy)

    def test_checklist_pair_metadata_and_legacy_unavailable_score(self):
        p = self.page
        draft = "It rains."
        ideas = [{"id": "idea1", "text": "It rains."}]
        report = trace_uptake(ideas, draft, lambda _: "bad")
        generated = p.evaluate(
            "() => reviewChecklist(planChecklist('It rains.', 'It rains.'), 'bad', 'bad')"
        )
        self.assertEqual(generated, report)
        self.assertIsNone(report["supported_share"])
        for invalid in [
            dict(report, valid_pairs=1),
            dict(report, invalid_pairs=False),
            dict(report, review_status="complete"),
            dict(report, supported_share=0),
            {k: v for k, v in report.items() if k != "invalid_pairs"},
        ]:
            p.click("#import")
            self.upload(json.dumps(invalid).encode())
            p.wait_for_selector("#fileError:visible")
            p.keyboard.press("Escape")
        for key in ("review_status", "valid_pairs", "invalid_pairs"):
            report.pop(key)
        report["supported_share"] = 0
        p.click("#import")
        self.upload(json.dumps(report).encode())
        p.wait_for_selector("#coverage")
        self.assertIn("0/1 valid review pairs", p.inner_text("#reportSummary"))
        self.assertIn("No complete review pairs", p.inner_text("#kept"))
        self.assertNotIn("%", p.inner_text("#coverage"))

    def test_import_report_metadata_boundaries_and_duplicate_keys(self):
        p = self.page
        prompt = "The fare is paid. The ticket is blue."
        votes = iter(["1 A 1\n2 A 2\n3 C -\n4 C -", "1 R 1\n2 R 2\n3 P -\n4 P -"])
        result = trace_ideas(
            prompt, ["Paid.", "Blue.", "Late.", "New."], lambda _: next(votes)
        )
        ledgers = []
        for provider in ("openai", "anthropic"):
            model = PROVIDERS[provider][0]
            stats = client_for(provider, model, budget=1).stats()
            ledgers.append({**stats, "requests": 1})
        usage = {
            "requests": 2,
            "estimated_usd": 0,
            "reserved_usd": 0,
            "failed": 0,
            "budget_usd": 1,
            "by_model": ledgers,
        }
        data = dict(
            result,
            model=ledgers[0]["model"],
            reviewer_model=ledgers[1]["model"],
            reviewer_provider="anthropic",
            usage=usage,
        )
        same = dict(
            data,
            reviewer_model=data["model"],
            reviewer_provider="openai",
            usage={**usage, "by_model": [{**ledgers[0], "requests": 2}]},
        )
        for valid in (same, data):
            blob = json.dumps(valid, indent=2).encode("utf-8-sig")
            p.click("#import")
            self.upload(blob)
            p.wait_for_selector("#load", state="hidden")
            self.assertEqual(p.inner_text("#reportTitle"), "Supported")
            with p.expect_download() as event:
                p.click("#save")
            self.assertEqual(event.value.path().read_bytes(), blob)
        bad_sources = [
            {"id": 1, "text": "The fare is paid."},
            {"id": 2, "text": " The ticket is blue."},
        ]
        invalid = [
            {**result, "requests": 6},  # No uniform batch size gives three batches.
            {**result, "sources": bad_sources},
            {**result, "counts": {**result["counts"], "unknown": 0}},
            {**result, "model": []},
            {**data, "reviewer_model": "wrong"},
            {**data, "reviewer_provider": "openai"},
            {**data, "reviewer_provider": 1},
            {**data, "usage": {**usage, "requests": 1}},
            {**data, "usage": {**usage, "estimated_usd": 0.1}},
        ]
        bad_files = [json.dumps(item) for item in invalid]
        bad_files.append(
            json.dumps(result).replace('"id": 1', r'"\u0069d": 2, "id": 1', 1)
        )
        p.locator("#claimList button").nth(2).click()
        for file in bad_files:
            p.click("#import")
            self.upload(file.encode())
            p.wait_for_selector("#fileError:visible")
            p.keyboard.press("Escape")
            self.assertEqual(p.inner_text("#reportTitle"), "Untraced")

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
