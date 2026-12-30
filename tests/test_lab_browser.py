"""Exercise the installed offline lab, its recorded evidence and local exports."""

import csv
import io
import os
import unittest
from collections import Counter

from contributionbench.blocks import PromptBlocks, decompose
from contributionbench.cases import parse_json
from contributionbench.lab import lab_html, routing_data
from contributionbench.suite import grade, validate_cases

try:
    from playwright.sync_api import Error, sync_playwright
except ImportError:
    sync_playwright = None


@unittest.skipUnless(sync_playwright, "Install Playwright to run the browser checks")
class LabBrowserTests(unittest.TestCase):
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
        self.page.set_default_timeout(4000)
        self.errors = []
        self.page.on("pageerror", lambda err: self.errors.append(str(err)))
        self.page.on("request", lambda req: self.errors.append(req.url))
        self.page.on(
            "console",
            lambda msg: self.errors.append(msg.text) if msg.type == "error" else None,
        )
        self.page.route("**/*", lambda route: route.abort())
        self.page.set_content(lab_html())

    def tearDown(self):
        self.assertEqual(self.errors, [])

    def download(self, button, filename):
        with self.page.expect_download() as action:
            self.page.click(button)
        self.assertEqual(action.value.suggested_filename, filename)
        return action.value.path().read_text(encoding="utf-8")

    def snapshot(self, mask, dev, held, saved):
        p = self.page
        self.assertEqual(p.is_checked("#rule"), mask[0] == "1")
        self.assertEqual(p.is_checked("#example"), mask[1] == "1")
        self.assertEqual(
            p.locator("#rows .active button").get_attribute("data-mask"), mask
        )
        for selector, expected in [
            ("#dev", dev),
            ("#verify", held),
            ("#tokens", saved),
        ]:
            self.assertEqual("".join(p.text_content(selector).split()), expected)

    def test_switches_compare_and_restore(self):
        p = self.page
        self.snapshot("01", "64/64", "43/96", "43/58")
        self.assertIn("Cut rejected", p.inner_text("#status"))
        self.assertIn("53 new errors", p.inner_text("#headline"))
        self.assertIn("Full PINE 8/8", p.inner_text("#detail"))
        self.assertIn("Selected MAPLE 8/8", p.inner_text("#detail"))
        p.press("#rule", "Space")
        self.snapshot("11", "64/64", "96/96", "0/58")
        p.uncheck("#example")
        self.snapshot("10", "64/64", "96/96", "15/58")
        self.assertIn("fresh cases", p.inner_text("#intro"))
        p.uncheck("#rule")
        self.snapshot("00", "32/64", "79/96", "58/58")
        self.assertIn("Failed development", p.inner_text("#status"))
        p.click('[data-mask="01"]')
        self.snapshot("01", "64/64", "43/96", "43/58")
        self.assertTrue(
            p.locator("#rule").evaluate("el => document.activeElement === el")
        )
        p.click("#reset")
        self.snapshot("11", "64/64", "96/96", "0/58")

    def test_model_filter_changes_denominators_disagreement_and_pairs(self):
        p = self.page
        mixed = p.locator("#tilelist button").nth(6)
        mixed.click()
        self.assertIn("A14", p.inner_text("#detail"))
        self.assertEqual(mixed.get_attribute("class"), "partial")
        for model, passes, kind, pairs in [
            ("gpt-6-luna", 11, "partial", 0),
            ("gpt-6.1-terra", 10, "miss", 1),
            ("gpt-6.2-sol", 12, "ok", 2),
            ("gpt-6.3-astra", 10, "miss", 3),
        ]:
            p.select_option("#model", model)
            self.snapshot("01", "16/16", f"{passes}/24", "43/58")
            self.assertEqual(mixed.get_attribute("class"), kind)
            self.assertIn("A14", p.inner_text("#detail"))
            self.assertEqual(
                p.inner_text("#rows tr.active td:last-child"), f"{pairs} / 12"
            )
        p.select_option("#model", "all")
        p.click('[data-split="pair"]')
        self.assertIn("6 / 48", p.inner_text("#overview"))
        self.assertEqual(p.locator("#detail .ticket").count(), 2)
        self.assertEqual(
            " ".join(p.locator("#detail mark").all_text_contents()),
            "still pending. also posted.",
        )
        p.locator("#tilelist button").nth(1).press("Enter")
        self.assertIn("B02", p.inner_text("#detail"))
        self.assertIn("B03", p.inner_text("#detail"))
        p.click('[data-mask="10"]')
        self.assertIn("46 / 48", p.inner_text("#overview"))

    def test_replay_and_help(self):
        p = self.page
        p.click('[data-split="development"]')
        self.assertEqual(p.locator("#tilelist button").count(), 8)
        p.click('[data-mask="00"]')
        p.select_option("#model", "gpt-6.2-sol")
        p.click("#replay")
        self.assertTrue(p.is_visible("#guide"))
        self.snapshot("01", "16/16", "12/24", "43/58")
        self.assertIn("12 / 24", p.inner_text("#guideResult"))
        self.assertIn("24 / 24", p.inner_text("#guideResult"))
        self.assertIn("Compressed rule", p.inner_text("#extra"))
        self.assertIn("12 / 12", p.inner_text("#extra tr:last-child"))
        p.keyboard.press("Escape")
        self.assertTrue(p.is_hidden("#guide"))
        self.assertEqual(p.locator("#tilelist button").count(), 12)
        self.assertEqual(
            p.get_attribute('[data-split="verification"]', "aria-pressed"), "true"
        )
        p.select_option("#model", "all")
        p.click("footer .help")
        self.assertIn("43 / 48", p.inner_text("#extra tr:last-child"))
        self.assertIn("32 / 32", p.inner_text("#extra tr:last-child"))
        p.click("#guide .close")
        self.assertTrue(p.is_hidden("#guide"))

    def test_header_links_and_actions_have_distinct_click_targets(self):
        p = self.page
        for width in (320, 370, 390, 640, 641, 760, 761, 801, 921, 1001, 1280):
            with self.subTest(width=width):
                p.set_viewport_size({"width": width, "height": 720})
                self.assertEqual(p.locator(".nav a:visible").count(), 2)
                self.assertTrue(p.is_visible("#compare") and p.is_visible("#own"))
                self.assertTrue(
                    p.locator(".nav a:visible,.nav button:visible").evaluate_all(
                        """items => items.every(item => {
                            const r = item.getBoundingClientRect();
                            const hit = document.elementFromPoint(
                                r.left + r.width / 2, r.top + r.height / 2);
                            return r.top >= 0 && r.left >= 0 && r.right <= innerWidth
                                && item.contains(hit)
                                && items.every(other => {
                                    const q = other.getBoundingClientRect();
                                    return other === item || q.right <= r.left ||
                                        q.left >= r.right || q.bottom <= r.top ||
                                        q.top >= r.bottom;
                                });
                        })"""
                    )
                )

    def test_narrow_layout_keeps_controls_reachable(self):
        p = self.page
        for width in (320, 390, 768):
            p.set_viewport_size({"width": width, "height": 720})
            for action in (
                "#reset",
                '[data-split="pair"]',
                '[data-mask="00"]',
                "#replay",
                "#own",
            ):
                p.click(action)
                self.assertTrue(
                    p.evaluate("document.documentElement.scrollWidth <= innerWidth")
                )
                if action in ("#replay", "#own"):
                    dialog = p.locator("dialog[open]")
                    self.assertTrue(
                        dialog.evaluate("el => el.scrollWidth <= el.clientWidth")
                    )
                    dialog.locator(".close").first.click()

    def test_csv_totals_and_model_subset(self):
        p = self.page
        rows = list(
            csv.DictReader(io.StringIO(self.download("#export", "routing-all.csv")))
        )
        self.assertEqual(len(rows), 1760)
        self.assertEqual(
            len({(r["model"], r["ticket_id"], r["prompt"], r["run"]) for r in rows}),
            1760,
        )
        self.assertEqual(
            Counter(r["split"] for r in rows),
            {"development": 256, "verification": 384, "pair": 960, "control": 160},
        )
        self.assertEqual(sum(int(r["correct"]) for r in rows), 1477)
        self.assertEqual(sum(int(r["input_tokens"]) for r in rows), 174176)
        self.assertEqual(sum(int(r["tokens_saved"]) for r in rows), 53280)
        self.assertEqual(sum(r["prompt"] == "Compressed rule" for r in rows), 224)
        tickets = {c["id"]: c["ticket"] for c in routing_data()["cases"]}
        for row in rows:
            self.assertEqual(row["ticket"], tickets[row["ticket_id"]])
            self.assertEqual(int(row["correct"]), row["observed"] == row["expected"])
        p.select_option("#model", "gpt-6-luna")
        single = self.download("#export", "routing-gpt-6-luna.csv")
        self.assertEqual(
            list(csv.DictReader(io.StringIO(single))),
            [r for r in rows if r["model"] == "gpt-6-luna"],
        )

    def test_copy_and_download_fallback_preserve_selected_template(self):
        p = self.page
        templates = routing_data()["templates"]
        # Keep this test entirely inside the page, including its clipboard.
        p.evaluate("""() => {
            Object.defineProperty(navigator, 'clipboard', {
                value: {writeText: async text => {window.copied = text}}
            });
            document.execCommand = () => false;
        }""")
        p.click("#copy")
        self.assertEqual(p.evaluate("window.copied"), templates["01"])
        p.click('[data-mask="10"]')
        p.evaluate("() => {navigator.clipboard.writeText = null}")
        self.assertEqual(self.download("#copy", "prompt.txt"), templates["10"])
        self.assertEqual(p.locator("body > textarea").count(), 0)

    def test_sample_requires_an_empty_project(self):
        p = self.page
        p.click("#own")
        for field in ("source", "d", "da", "v", "va"):
            selector = "#" + field
            self.assertFalse(p.locator(selector).evaluate("el => el.spellcheck"))
            p.fill(selector, "My work")
            self.assertTrue(p.is_disabled("#seed"))
            p.keyboard.press("Escape")
            p.click("#own")
            self.assertEqual(p.input_value(selector), "My work")
            p.click("#clear")
            self.assertTrue(p.is_enabled("#seed"))

    def test_plain_project_preserves_cli_lock_suggestions(self):
        p = self.page
        p.click("#own")
        p.click("#seed")
        for middle in (
            "Don't disclose.\n\n严禁共享。\n\nMandatory review.\n\n必填字段。",
            "Safety:\n\nFirst rule.\n\nSecond rule.\n\nExamples:\nAn example.",
            "Task: Route.\n\n隐私：保密。\n\nResponse format: One word.",
            "Unrelated mustard.\n\nprohibited.\n\n不可省略。\n\nA forbidden detail.",
        ):
            source = "Start.\n\n" + middle + "\n\nOptional examples."
            p.fill("#source", source)
            received = PromptBlocks.from_json(self.download("#manifest", "blocks.json"))
            self.assertEqual(received, decompose(source))

    def test_local_project_exports_preserve_text_and_locks(self):
        p = self.page
        p.click("#own")
        self.assertTrue(p.is_disabled("#manifest"))
        p.click("#seed")
        self.assertTrue(p.is_enabled("#cases"))
        markup = '</script><img src="missing" onerror="alert(1)">'
        source = (
            "Respond in one word.\n\n"
            + markup
            + "\n\nNever change the ID.\n\n明天见。\n"
        )
        p.fill("#source", source)
        locks = p.locator("#preview input")
        self.assertEqual(locks.count(), 4)
        self.assertTrue(locks.first.is_disabled())
        self.assertTrue(locks.first.is_checked())
        self.assertTrue(locks.nth(2).is_checked())
        locks.nth(1).check()
        self.assertEqual(p.locator("#preview img").count(), 0)
        self.assertIn(markup, p.inner_text("#preview"))
        p.fill("#d", markup)
        p.fill("#da", "  GREEN  ")
        p.fill("#v", "Another case")
        p.fill("#va", "蓝")
        blocks = PromptBlocks.from_json(self.download("#manifest", "blocks.json"))
        cases = [
            parse_json(line)
            for line in self.download("#cases", "cases.jsonl").splitlines()
        ]
        validate_cases(cases)
        self.assertEqual(blocks.fields, ("b04",))
        self.assertEqual(blocks.prompt("1"), source)
        self.assertEqual(blocks.locked, ("b01", "b02", "b03"))
        self.assertEqual([c["split"] for c in cases], ["dev", "verify"])
        self.assertEqual(cases[0]["input"], markup)
        self.assertEqual([c["expected"]["answer"] for c in cases], ["GREEN", "蓝"])
        p.click("#clear")
        for name in ("source", "d", "da", "v", "va"):
            self.assertEqual(p.input_value("#" + name), "")
        self.assertTrue(p.is_disabled("#cases"))
        self.assertTrue(p.is_disabled("#manifest"))

    def test_invalid_wizard_inputs_block_both_downloads(self):
        p = self.page
        p.click("#own")
        p.click("#seed")
        for sel, bad in [
            ("#source", "One paragraph"),
            ("#source", "Task\n\n## Markdown\n\nInstructions"),
            ("#source", "Task\n\n~~~\nCode\n~~~"),
            ("#source", "Task\n\nNever change this."),
            ("#source", "\n\n".join(["Line"] * 18)),
            ("#v", "  " + p.input_value("#d") + "  "),
            ("#da", ""),
            ("#va", "Two\u2028lines"),
        ]:
            with self.subTest(selector=sel, bad=bad):
                p.fill(sel, bad)
                self.assertTrue(p.is_disabled("#manifest"))
                self.assertTrue(p.is_disabled("#cases"))
                p.click("#clear")
                p.click("#seed")
                self.assertTrue(p.is_enabled("#manifest"))

    def test_project_keeps_overlong_pastes_visible_until_corrected(self):
        p = self.page
        p.click("#own")
        p.click("#seed")
        for selector, limit in (
            ("#source", 24000),
            ("#d", 4000),
            ("#v", 4000),
            ("#da", 1000),
            ("#va", 1000),
        ):
            with self.subTest(selector=selector):
                prefix = "Task\n\n" if selector == "#source" else selector
                value = prefix + "x" * (limit - len(prefix) - 1) + "🌲"
                p.fill(selector, "")
                p.keyboard.insert_text(value + "!")
                self.assertEqual(p.input_value(selector), value + "!")
                self.assertEqual(p.get_attribute(selector, "aria-invalid"), "true")
                self.assertIn(f"{limit:,}", p.inner_text("#warning"))
                self.assertTrue(p.is_disabled("#manifest"))
                self.assertTrue(p.is_disabled("#cases"))
                p.press(selector, "Backspace")
                self.assertEqual(p.input_value(selector), value)
                self.assertTrue(p.is_enabled("#manifest"))
                self.assertTrue(p.is_enabled("#cases"))

    def test_project_preserves_input_lines_and_rejects_answer_line_breaks(self):
        p = self.page
        p.click("#own")
        p.click("#seed")
        for field in ("#da", "#va"):
            for text in ("yes\nno", "yes\n", "\nno", "a\u2029b"):
                p.fill(field, text)
                self.assertEqual(p.input_value(field), text)
                self.assertIn("one line", p.inner_text(field + "Error"))
                self.assertTrue(p.is_disabled("#cases"))
                self.assertTrue(p.is_disabled("#manifest"))
            p.fill(field, "OK")
        inputs = ["One\n\nTwo\n", " One\nThree\n四\u2028五\u2029六\x85七 "]
        p.fill("#d", inputs[0])
        p.fill("#v", inputs[1])
        text = self.download("#cases", "cases.jsonl")
        cases = [parse_json(line) for line in text.splitlines()]
        validate_cases(cases)
        self.assertEqual([c["input"] for c in cases], inputs)

    def test_project_revalidates_before_download(self):
        p = self.page
        p.click("#own")
        p.click("#seed")
        # A change without an input event leaves the buttons temporarily enabled.
        for field, value in [("#va", r"bad\0answer"), ("#source", r"bad\uD800")]:
            p.eval_on_selector(field, f"el => el.value = '{value}'")
            p.click("#cases")
            self.assertIn("invalid Unicode", p.inner_text("#warning"))
            self.assertTrue(p.is_disabled("#manifest"))
            self.assertTrue(p.is_disabled("#cases"))
            p.click("#clear")
            p.click("#seed")

    def test_compare_preserves_tied_totals_and_shows_each_direction(self):
        p = self.page
        p.click("#compare")
        self.assertTrue(p.is_disabled("#saveAnswers"))
        p.click("#answerSample")
        self.assertIn("Full 2/4", p.inner_text("#matchScore"))
        self.assertIn("Candidate 2/4", p.inner_text("#matchScore"))
        for kind, outcome in [
            ("loss", "New error"),
            ("win", "Fixed"),
            ("miss", "Still wrong"),
            ("both", "Both correct"),
        ]:
            button = p.locator(f"#outcomes [data-kind={kind}]")
            self.assertEqual(button.locator("strong").inner_text(), "1")
            button.click()
            visible = p.locator("#answerRows fieldset:visible")
            self.assertEqual(visible.count(), 1)
            self.assertEqual(visible.locator(".caseResult").inner_text(), outcome)
        scores = self.download("#saveAnswers", "answer-comparison.csv")
        self.assertNotIn("NORTH", scores)
        self.assertEqual(
            list(csv.reader(io.StringIO(scores))),
            [
                ["row", "full_correct", "candidate_correct", "outcome"],
                ["1", "1", "0", "new_error"],
                ["2", "0", "1", "fixed"],
                ["3", "0", "0", "still_wrong"],
                ["4", "1", "1", "both_correct"],
            ],
        )
        p.click("#allAnswers")
        self.assertEqual(p.locator("#answerRows fieldset:visible").count(), 4)
        p.keyboard.press("Escape")
        self.snapshot("01", "64/64", "43/96", "43/58")
        p.click("#compare")
        self.assertIn("4 scored", p.inner_text("#matchCount"))
        p.click("#clearAnswers")
        self.assertTrue(p.is_disabled("#saveAnswers"))
        self.assertTrue(p.is_enabled("#importButton"))

    def test_compare_edits_blank_answers_zero_scores_and_narrow_layout(self):
        p = self.page
        p.click("#compare")
        fields = p.locator("#answerRows textarea")
        for i, value in enumerate(["蓝", "红", "白", "OK", "OK", "  "]):
            fields.nth(i).fill(value)
        self.assertIn("Neither version matched", p.inner_text("#matchNote"))
        self.assertEqual(p.inner_text("#matchCount"), "1 scored · 1 incomplete")
        scores = self.download("#saveAnswers", "answer-comparison.csv")
        self.assertIn("2,,,excluded", scores)
        fields.nth(5).fill("ok")
        self.assertIn("Candidate 0/2", p.inner_text("#matchScore"))
        self.assertIn("matched no expected", p.inner_text("#matchNote"))
        fields.nth(5).fill("  OK\n")
        self.assertIn("Candidate 1/2", p.inner_text("#matchScore"))
        p.click("#addAnswer")
        self.assertEqual(fields.count(), 9)
        p.get_by_role("button", name="Remove case 3").click()
        self.assertEqual(fields.count(), 6)
        for width in (320, 390, 680, 768, 1280):
            p.set_viewport_size({"width": width, "height": 740})
            self.assertTrue(
                p.evaluate("document.documentElement.scrollWidth <= innerWidth")
            )
            self.assertTrue(
                p.locator("#comparison").evaluate(
                    "el => el.scrollWidth <= el.clientWidth"
                )
            )

    def test_compare_csv_quotes_multiline_and_private_values(self):
        p = self.page
        p.click("#compare")
        data = io.StringIO()
        writer = csv.writer(data)
        writer.writerow(["expected", "full", "candidate"])
        secret = 'First "private",\nsecond'
        writer.writerow([secret, " " + secret, "<img src=missing>"])
        writer.writerow(["=formula", "no", "=formula"])
        writer.writerow(["Missing", "yes", ""])
        p.set_input_files(
            "#importFile",
            {
                "name": "a.csv",
                "mimeType": "text/csv",
                "buffer": data.getvalue().encode("utf-8-sig"),
            },
        )
        p.wait_for_selector("#answerRows [data-kind=loss]")
        self.assertEqual(p.locator("#answerRows textarea").first.input_value(), secret)
        self.assertEqual(p.locator("#answerRows img").count(), 0)
        self.assertEqual(p.inner_text("#matchCount"), "2 scored · 1 incomplete")
        self.assertTrue(p.is_disabled("#importButton"))
        scores = self.download("#saveAnswers", "answer-comparison.csv")
        for text in ("private", "formula", "Missing", "img"):
            self.assertNotIn(text, scores)

    def test_compare_incomplete_csv_flags_partial_scores_and_filters_cases(self):
        p = self.page
        p.set_viewport_size({"width": 320, "height": 740})
        p.click("#compare")
        p.set_input_files(
            "#importFile",
            {
                "name": "partial.csv",
                "mimeType": "text/csv",
                "buffer": b"expected,full,candidate\nA,A,A\nB,B,\n,,\n",
            },
        )
        p.wait_for_selector("#coverage:visible")
        self.assertIn("Partial scores", p.inner_text("#matchScore"))
        self.assertIn("1 of 2", p.inner_text("#coverageNote"))
        self.assertIn("exclude", p.inner_text("#coverageNote"))
        self.assertNotIn("every", p.inner_text("#matchNote"))
        self.assertTrue(
            p.locator("#comparison").evaluate("el => el.scrollWidth <= el.clientWidth")
        )
        p.click("#showIncomplete")
        visible = p.locator("#answerRows fieldset:visible")
        self.assertEqual(visible.count(), 1)
        self.assertEqual(visible.locator("legend").inner_text(), "Case 02")
        scores = self.download("#saveAnswers", "answer-comparison.csv")
        self.assertIn("1,1,1,both_correct", scores)
        self.assertIn("2,,,excluded", scores)
        visible.locator("textarea[aria-invalid=true]").fill("B")
        self.assertTrue(p.is_hidden("#coverage"))
        self.assertIn("Candidate 2/2", p.inner_text("#matchScore"))
        self.assertEqual(visible.count(), 2)
        p.click("#clearAnswers")
        p.locator("#answerRows textarea").first.fill("X")
        self.assertIn("No complete cases", p.inner_text("#matchScore"))
        self.assertIn("0 of 1", p.inner_text("#coverageNote"))
        self.assertTrue(p.is_disabled("#saveAnswers"))

    def test_compare_unicode_trimming_and_empty_records_before_limit(self):
        p = self.page
        p.click("#compare")
        cases = [("YES", "YES", "\ufeffYES"), ("ALPHA", "\x85ALPHA", "ALPHA")]
        payload = "expected,full,candidate\n" + " ,\t,\x85\n" * 201
        payload += "".join(",".join(row) + "\n" for row in cases)
        p.set_input_files(
            "#importFile",
            {"name": "scores.csv", "mimeType": "text/csv", "buffer": payload.encode()},
        )
        p.wait_for_selector("#answerRows [data-kind=loss]")
        self.assertEqual(p.locator("#answerRows fieldset").count(), 2)
        self.assertIn("Full 2/2", p.inner_text("#matchScore"))
        self.assertIn("Candidate 1/2", p.inner_text("#matchScore"))
        scores = self.download("#saveAnswers", "answer-comparison.csv")
        rows = list(csv.DictReader(io.StringIO(scores)))
        self.assertEqual([row["row"] for row in rows], ["1", "2"])
        for row, (expected, full, candidate) in zip(rows, cases, strict=True):
            for key, value in [("full", full), ("candidate", candidate)]:
                self.assertEqual(
                    int(row[key + "_correct"]),
                    grade(value, {"answer": expected})["answer"],
                )

    def test_compare_invalid_csv_does_not_replace_rows(self):
        p = self.page
        p.click("#compare")
        header = b"expected,full,candidate\n"
        for bad in (
            b"full,expected,candidate\nA,B,C",
            header + b'A,B,"unclosed',
            header + b"A,B,C\nD,E",
            header + b"1,2,3,4\n",
            header + b"1,2,\xff",
            header + b"1,2,\0",
            header + b"A,B,C\n" * 201,
            b"x" * 1048577,
        ):
            p.click("#clearAnswers")
            p.set_input_files(
                "#importFile",
                {"name": "a.csv", "mimeType": "text/csv", "buffer": bad},
            )
            p.wait_for_selector("#importNote:visible")
            self.assertTrue(p.is_disabled("#saveAnswers"))
            self.assertEqual(p.locator("#answerRows fieldset").count(), 2)
