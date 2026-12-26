"""Pair attribution tests using the standard library and deterministic callbacks."""

import json
import math
import unittest
from unittest.mock import Mock, call

from contributionbench.gguf import _align
from contributionbench.pair import MAX_CHARS, MAX_PASSAGES, influence


def _lengths(prompt, units):
    return [len(text) for text in units]


class PairTests(unittest.TestCase):
    def test_signed_scores_use_total_baseline_and_no_raw_prompts(self):
        scorer = Mock(side_effect=[[8, 2], [4, 10]])
        result = influence("private prompt", "Short. Long!", scorer, baseline="control")
        self.assertEqual(
            scorer.call_args_list,
            [
                call("control", ["Short. ", "Long!"]),
                call("private prompt", ["Short. ", "Long!"]),
            ],
        )
        self.assertEqual(result["baseline_nats"], 10)
        self.assertEqual(result["prompt_nats"], 14)
        self.assertEqual(result["delta_nats"], -4)
        self.assertEqual(result["score"], -0.4)
        self.assertIsNone(result["tokens"])
        first, second = result["passages"]
        self.assertEqual([first["score"], second["score"]], [0.5, -4])
        self.assertEqual([first["impact"], second["impact"]], [0.4, -0.8])
        stored = json.dumps(result, allow_nan=False)
        self.assertNotIn("private prompt", stored)
        self.assertNotIn("control", stored)

    def test_bilingual_sentences_and_lines_preserve_every_character(self):
        parts = [
            " \r\n  Prices rose 1.5%.\r\n\n ",
            "“这是第一句。”",
            "再来一句！？\t",
            "Model v2.1\n",
            "Last line  ",
        ]
        output = "".join(parts)
        scorer = Mock(side_effect=_lengths)
        result = influence("  request\n", output, scorer)
        self.assertEqual(
            scorer.call_args_list, [call("", parts), call("  request\n", parts)]
        )
        self.assertEqual([row["text"] for row in result["passages"]], parts)
        self.assertEqual(result["score"], 0)

    def test_dense_text_and_maximum_unicode_length(self):
        output = "🤔！" * (MAX_CHARS // 2)
        rows = influence("中" * MAX_CHARS, output, _lengths)["passages"]
        self.assertEqual(len(rows), MAX_PASSAGES)
        self.assertEqual("".join(row["text"] for row in rows), output)
        self.assertEqual(sum(row["baseline_nats"] for row in rows), MAX_CHARS)

    def test_exact_answer_and_token_counts_survive_merge(self):
        def scorer(prompt, units):
            # The first token ends in the second sentence, leaving the first
            # sentence without a token. The third sentence stays separate.
            _, counts, _ = _align(units, [b"A. B. ", b"C."])
            scorer.unit_token_counts = counts
            return [2, 4] if prompt == "" else [1, 2]

        result = influence("x", "A. B. C.", scorer)
        self.assertEqual([p["text"] for p in result["passages"]], ["A. B. ", "C."])
        self.assertEqual([p["tokens"] for p in result["passages"]], [1, 1])
        self.assertEqual(result["tokens"], 2)
        self.assertEqual(result["score"], 0.5)
        self.assertAlmostEqual(
            sum(r["impact"] for r in result["passages"]), result["score"]
        )

    def test_zero_count_callback_and_mutable_buffer(self):
        buffer = []

        def scorer(prompt, units):
            scorer.unit_token_counts = [0, 2] if len(units) == 2 else [2]
            buffer[:] = [0, 7] if len(units) == 2 else [2 if prompt else 4]
            return buffer

        result = influence("x", "A! B.", scorer)
        self.assertEqual(result["score"], 0.5)
        self.assertEqual(result["tokens"], 2)
        self.assertEqual(result["passages"][0]["text"], "A! B.")

    def test_near_zero_passage_does_not_erase_negative_impact(self):
        scorer = Mock(side_effect=[[0, 4], [2, 1]])
        result = influence("x", "One\nTwo", scorer)
        first, second = result["passages"]
        self.assertIsNone(first["score"])
        self.assertEqual(first["impact"], -0.5)
        self.assertEqual(second["impact"], 0.75)
        self.assertEqual(result["score"], 0.25)

    def test_plain_needs_explicit_baseline(self):
        scorer = Mock(template="plain", side_effect=_lengths)
        with self.assertRaisesRegex(ValueError, "plain"):
            influence("x", "y", scorer)
        scorer.assert_not_called()
        self.assertEqual(influence("x", "y", scorer, baseline="z")["score"], 0)

    def test_bad_text_fails_before_inference(self):
        scorer = Mock()
        for name in ("prompt", "output", "baseline"):
            for value in (None, 1, " ", "\x00", "\ud800", "a" * (MAX_CHARS + 1)):
                args = {"prompt": "p", "output": "a", "baseline": ""}
                args[name] = value
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                    influence(**args, scorer=scorer)
        for prompt, output in (("", "a"), ("p", "")):
            with self.assertRaises(ValueError):
                influence(prompt, output, scorer)
        scorer.assert_not_called()

    def test_numeric_guards(self):
        for invalid in (
            [0],
            [1e-8],
            [-1],
            [True],
            [math.nan],
            [math.inf],
            "x",
            [1, 2],
            [],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                influence("x", "y", Mock(return_value=invalid))
        with self.assertRaisesRegex(ValueError, "range"):
            influence("x", "y", Mock(side_effect=[[1e-7], [1e308]]))
        with self.assertRaisesRegex(ValueError, "range"):
            influence("x", "a\nb", Mock(return_value=[1e308, 1e308]))

    def test_token_checks_and_unrelated_failures_propagate(self):
        def changed_counts(prompt, units):
            changed_counts.unit_token_counts = [1 if prompt else 2]
            return [3]

        with self.assertRaisesRegex(ValueError, "changed"):
            influence("p", "a", changed_counts)
        for counts in ([1, 2], [-1], [True], [0]):
            with self.assertRaises(ValueError):
                influence("p", "a", Mock(return_value=[2], unit_token_counts=counts))
        failure = Mock(side_effect=ValueError("exceeding context"))
        with self.assertRaisesRegex(ValueError, "context"):
            influence("x", "first\nsecond", failure)
        failure.assert_called_once()
