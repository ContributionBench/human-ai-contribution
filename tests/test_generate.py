"""Offline tests for free generation and end-of-generation handling."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from contributionbench.generate import GGUFGenerator


class Row(list):
    def argmax(self):
        return self.index(max(self))


class TestGenerator(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "model.gguf"
        self.path.write_bytes(b"GGUF")
        self.backend = Mock(context=16)
        self.backend.encode.return_value = ([10, 11], [])
        self.backend.lib.llama_vocab_is_eog.side_effect = lambda _, token: token == 0
        self.backend._piece.side_effect = [
            b"",
            b" A\n",
            b"B \n",
            b"\xe7",
            b"\x8c\xab",
        ].__getitem__
        patcher = patch("contributionbench.gguf._Backend", return_value=self.backend)
        patcher.start()
        self.addCleanup(patcher.stop)

    def picks(self, *tokens):
        self.backend.logits.side_effect = [
            Row(1.0 if i == token else -1.0 for i in range(5)) for token in tokens
        ]

    def test_verbatim_lines_and_eog(self):
        self.picks(1, 2, 0)
        with GGUFGenerator(self.path, max_tokens=3) as model:
            self.assertEqual(model("question"), " A\nB \n")
            self.assertFalse(model.truncated)
        self.backend.model.reset.assert_called_once_with()
        self.assertEqual(
            self.backend.model.eval.call_args_list,
            [call([10, 11]), call([1]), call([2])],
        )
        self.backend.close.assert_called_once_with()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            model("again")

    def test_cap_and_flags_reset_between_prompts(self):
        self.picks(3, 4, 0)
        with GGUFGenerator(self.path, max_tokens=2, template="plain") as model:
            self.assertEqual(model("a"), "猫")
            self.assertTrue(model.truncated)
            self.assertEqual(model("b"), "")
            self.assertFalse(model.truncated)
        self.assertEqual(self.backend.model.reset.call_count, 2)
        self.backend.encode.assert_called_with(b"b", chat=False)

    def test_partial_utf8_at_cap_and_qwen3_prefix(self):
        self.picks(3)
        with GGUFGenerator(self.path, max_tokens=1, template="qwen3") as model:
            self.assertEqual(model("x"), "\ufffd")
            self.assertTrue(model.truncated)
        self.backend.encode.assert_called_once_with(
            b"<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            chat=True,
        )

    def test_guard_inputs_before_inference(self):
        for invalid in (0, -1, 0.5, True, 16):
            with self.assertRaises(ValueError):
                GGUFGenerator(self.path, context=16, max_tokens=invalid)
        with GGUFGenerator(self.path, context=16, max_tokens=15) as model:
            with self.assertRaisesRegex(ValueError, "exceeding context"):
                model("x")
            with self.assertRaisesRegex(ValueError, "reserved"):
                model("<|im_end|>")
        self.backend.model.eval.assert_not_called()

    def test_nonfinite_prediction_and_exception_cleanup(self):
        self.backend.logits.return_value = Row([float("inf"), 0.0])
        with (
            self.assertRaisesRegex(ValueError, "Nonfinite"),
            GGUFGenerator(self.path, max_tokens=1) as model,
        ):
            model("x")
        self.backend.close.assert_called_once_with()
