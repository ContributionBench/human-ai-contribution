import json
import unittest
from itertools import product

from contributionbench.blocks import PromptBlocks, decompose


class SplitTests(unittest.TestCase):
    def roundtrip(self, source):
        blocks = decompose(source)
        loaded = PromptBlocks.from_json(json.dumps(blocks.to_dict()))
        self.assertEqual(loaded, blocks)
        self.assertEqual(loaded.fingerprint, blocks.fingerprint)
        self.assertEqual(loaded.prompt("1" * len(loaded.fields)), source)
        self.assertEqual(blocks, decompose(source))
        return loaded

    def test_separators_and_unicode_costs(self):
        first = "\ufeff  Summarize.  "
        a, b, c = "\r\n \t\r\n🚂车", "\r\rCafe\u0301", "\n\nLast.\n  \n"
        blocks = self.roundtrip(first + a + b + c)
        self.assertEqual(blocks.locked, ("b01",))
        self.assertEqual(blocks.fields, ("b02", "b03", "b04"))
        self.assertEqual(blocks.costs, {"b02": 8, "b03": 7, "b04": len(c)})
        self.assertEqual(blocks.prompt("000"), first)
        for bits in product("01", repeat=3):
            kept = [x for x, bit in zip((a, b, c), bits) if bit == "1"]
            prompt = blocks.prompt("".join(bits))
            self.assertEqual(prompt, first + "".join(kept))
            self.assertEqual(
                len(prompt) - len(first),
                sum(n for n, bit in zip(blocks.costs.values(), bits) if bit == "1"),
            )

    def test_headings_keep_bodies_and_mandatory_children(self):
        first = "# Task\nFind a train."
        notes = "\n## Notes\nA\n\nB"
        rules = "\n## Requirements\nUse the timetable.\n### Dates\nToday."
        sample = "\n## Example\nTrain A."
        required = "\n## 输出格式\n单行"
        blocks = self.roundtrip(first + notes + rules + sample + required)
        self.assertEqual(blocks.fields, ("b02", "b05"))
        self.assertEqual(blocks.prompt("00"), first + rules + required)
        self.assertEqual(blocks.prompt("01"), first + rules + sample + required)

    def test_prose_and_plain_labels(self):
        blocks = self.roundtrip(
            "Choose.\n\nHint.\n\nNever disclose names.\n\n必须保密。"
            "\n\nRules:\n\nA\n\nB\n\nNotes:\nOther."
        )
        self.assertEqual(
            blocks.prompt("00"),
            "Choose.\n\nNever disclose names.\n\n必须保密。\n\nRules:\n\nA\n\nB",
        )

    def test_fences_with_false_closers_and_headings(self):
        for char in ("`", "~"):
            with self.subTest(fence=char):
                fence = char * 4
                body = (
                    "\n\n  "
                    + fence
                    + "python\n\n# Required\n"
                    + char * 3
                    + "\n"
                    + fence
                    + "text\n\n# Example\n"
                    + fence
                    + char
                )
                blocks = self.roundtrip("Task." + body + "\n\nPostscript.")
                self.assertEqual(blocks.prompt("10"), "Task." + body)
                self.assertEqual(blocks.prompt("01"), "Task.\n\nPostscript.")

    def test_unclosed_fence_and_indented_code(self):
        code = "\n\n    def f():\n\n        return 1"
        rest = "\n\n~~~\n# Rules\n\nMore\n"
        blocks = self.roundtrip("Explain." + code + rest)
        self.assertEqual(blocks.prompt("10"), "Explain." + code)
        self.assertEqual(blocks.prompt("01"), "Explain." + rest)

    def test_no_optional_or_arbitrary_truncation(self):
        source = "Preserve every line.\nNo blank line here.\n"
        self.assertEqual(self.roundtrip(source).prompt(""), source)
        long = "\n\n".join(f"Paragraph {i}" for i in range(160))
        self.assertEqual(len(self.roundtrip(long).fields), 159)

    def test_invalid_inputs(self):
        for source in ("", "\n \t", "abc\0", "\ud800", None, 42):
            with self.subTest(source=source), self.assertRaises(ValueError):
                decompose(source)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.source = "Find the train.\n\nUse the map. See note."
        self.blocks = decompose(self.source)

    def test_split_merge_relock(self):
        data = self.blocks.to_dict()
        data["blocks"][1:] = [
            {"id": "map", "text": "\n\nUse the map.", "locked": True},
            {"id": "note", "text": " See note.", "locked": False},
        ]
        split = PromptBlocks.from_dict(data)
        self.assertEqual(split.fields, ("note",))
        self.assertEqual(split.prompt("1"), self.source)
        self.assertEqual(split.prompt("0"), "Find the train.\n\nUse the map.")
        data["blocks"][1]["text"] += data["blocks"].pop()["text"]
        merged = PromptBlocks.from_dict(data)
        self.assertEqual(merged.prompt(""), self.source)
        self.assertNotEqual(split.fingerprint, merged.fingerprint)
        self.assertEqual(split.prompt("1"), self.source)
        self.assertEqual(self.blocks.fields, ("b02",))
        self.assertNotIn("train", repr(split))
        self.assertNotIn("train", repr(split.blocks))

    def test_fingerprint_sensitive_to_id_order_lock_and_content(self):
        blocks = decompose("Task.\n\nA\n\nB")
        for key, value in [("locked", True), ("id", "renamed"), ("text", "\n\nC")]:
            data = blocks.to_dict()
            data["blocks"][1][key] = value
            self.assertNotEqual(
                PromptBlocks.from_dict(data).fingerprint, blocks.fingerprint
            )
        data = blocks.to_dict()
        data["blocks"][1:] = data["blocks"][1:][::-1]
        self.assertNotEqual(
            PromptBlocks.from_dict(data).fingerprint, blocks.fingerprint
        )

    def test_unsafe_joins_across_multiple_removals(self):
        data = self.blocks.to_dict()
        data["blocks"][1:] = [
            {"id": "a", "text": " First ", "locked": False},
            {"id": "b", "text": " Second ", "locked": False},
            {"id": "c", "text": "Tail", "locked": True},
        ]
        with self.assertRaisesRegex(ValueError, "join text"):
            PromptBlocks.from_dict(data)
        data["blocks"][0]["text"] += " "
        blocks = PromptBlocks.from_dict(data)
        self.assertEqual(blocks.prompt("00"), "Find the train. Tail")

    def test_reject_broken_code_and_crlf(self):
        for a, b in [("Task.\n```\nA", "\nB\n```"), ("Task.\r", "\nExample.")]:
            data = self.blocks.to_dict()
            data["blocks"][0]["text"] = a
            data["blocks"][1]["text"] = b
            with self.assertRaisesRegex(ValueError, "intact"):
                PromptBlocks.from_dict(data)

    def test_invalid_schema_and_masks(self):
        for value in ([], None, {}, {"blocks": []}, {"blocks": "abc"}, {"blocks": [2]}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                PromptBlocks.from_dict(value)
        for edit in (
            {"locked": 1},
            {"locked": False},
            {"text": " "},
            {"id": "b02"},
            {"id": "bad name"},
            {"note": "extra"},
        ):
            data = self.blocks.to_dict()
            data["blocks"][0].update(edit)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                PromptBlocks.from_dict(data)
        data = self.blocks.to_dict()
        del data["blocks"][1]["locked"]
        with self.assertRaises(ValueError):
            PromptBlocks.from_dict(data)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            PromptBlocks.from_json('{"blocks":[],"blocks":[]}')
        for mask in (0, None, "01", "x", "", " "):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                self.blocks.prompt(mask)
