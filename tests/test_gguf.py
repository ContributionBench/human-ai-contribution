"""Offline checks for token alignment, conditioning and local scorer lifecycle."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from contributionbench.gguf import GGUFScorer, _Backend


class ByteBackend(_Backend):
    """One token per byte except for 'ab' and the two chat delimiters."""

    special = (b"<|im_start|>", b"<|im_end|>")
    table = [bytes([i]) for i in range(256)] + [b"ab", *special]

    def __init__(self, path, context, threads):
        self.context = context
        self.model = Mock()
        self.model.tokenize.side_effect = self.tokenize
        self.nv = len(self.table)
        self.vocab = object()
        self.lib = Mock()
        self.lib.llama_vocab_is_control.return_value = False
        self.lib.llama_vocab_is_eog.return_value = False
        self.losses = Mock(
            side_effect=lambda p, t: [float(i + 1) for i in range(len(t))]
        )

    def tokenize(self, raw, add_bos, special):
        ids = []
        merges = [b"ab", *self.special] if special else [b"ab"]
        while raw:
            piece = next((m for m in merges if raw.startswith(m)), raw[:1])
            ids.append(self.table.index(piece))
            raw = raw[len(piece) :]
        return ids

    def _piece(self, token):
        return self.table[token]


class TestScorer(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "test.gguf"
        self.path.write_bytes(b"GGUF")

    def scorer(self, **options):
        with patch("contributionbench.gguf._Backend", ByteBackend):
            return GGUFScorer(self.path, **options)

    def test_exact_prefix_and_separate_literal_target(self):
        chat = b"<|im_start|>user\n test \n<|im_end|>\n<|im_start|>assistant\n"
        for template, expected in [
            ("plain", b" test \n"),
            ("chatml", chat),
            ("qwen3", chat + b"<think>\n\n</think>\n\n"),
        ]:
            with (
                self.subTest(template=template),
                self.scorer(template=template) as score,
            ):
                self.assertEqual(score(" test \n", ["x\n", "ab"]), [3.0, 3.0])
                self.assertEqual(score.unit_token_counts, (2, 1))
                self.assertEqual(score.crossing_tokens, ())
                tokenize = score._backend.model.tokenize
                self.assertEqual(tokenize.call_count, 2)
                self.assertEqual(
                    tokenize.call_args_list[0],
                    unittest.mock.call(
                        expected, add_bos=False, special=template != "plain"
                    ),
                )
                tokenize.assert_called_with(b"x\nab", add_bos=False, special=False)

    def test_utf8_byte_partition_and_crossings(self):
        with self.scorer() as score:
            # The tokenizer divides one code point and joins two units.
            self.assertEqual(score("", ["猫a", "b!"]), [6.0, 9.0])
            self.assertEqual(score.unit_token_counts, (3, 2))
            self.assertEqual(score.crossing_tokens, (3,))
            self.assertEqual(score("", ["猫ab!"]), [15.0])
            self.assertEqual(score.crossing_tokens, ())
            with self.assertRaisesRegex(ValueError, "no assigned tokens"):
                score("", ["a", "b!"])
            self.assertEqual(score.unit_token_counts, ())

    def test_input_validation_before_decode(self):
        with self.scorer(template="plain") as score:
            for prompt, units in [
                (None, ["a"]),
                ("", ["a"]),
                ("x", []),
                ("x", "abc"),
                ("x", [None]),
                ("x", ["a", ""]),
                ("x", ["\x00"]),
                ("<|im_start|>", ["a"]),
                ("x", ["<", "|im_end|>"]),
                ("<think>", ["a"]),
                ("x", ["</think>"]),
                ("x", ["\ud800"]),
            ]:
                with (
                    self.subTest(prompt=prompt, units=units),
                    self.assertRaises(ValueError),
                ):
                    score(prompt, units)
            score._backend.losses.assert_not_called()

    def test_context_is_inclusive_without_truncation(self):
        with self.scorer(template="plain", context=3) as score:
            self.assertEqual(score("a", ["bc"]), [3.0])
            with self.assertRaisesRegex(ValueError, "exceeding context"):
                score("aa", ["bc"])
            self.assertEqual(score._backend.losses.call_count, 1)

    def test_incompatible_tokenizers_fail(self):
        with self.scorer() as score:
            score._backend.special = ()
            with self.assertRaisesRegex(ValueError, "ChatML"):
                score("a", ["b"])
        with self.scorer(template="plain") as score:
            score._backend.lib.llama_vocab_is_eog.side_effect = lambda _, t: (
                t == ord("b")
            )
            with self.assertRaisesRegex(ValueError, "control"):
                score("a", ["b"])
            score._backend._piece = lambda _: b"!"
            with self.assertRaisesRegex(ValueError, "changed"):
                score("a", ["b"])

    def test_invalid_losses_fail_and_close_is_idempotent(self):
        with self.scorer() as score:
            model = score._backend.model
            for values in ([float("nan")], [float("inf")], [-1], [], [1, 2]):
                score._backend.losses.side_effect = None
                score._backend.losses.return_value = values
                with self.assertRaises(ValueError):
                    score("x", ["y"])
        score.close()
        model.close.assert_called_once_with()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            score("x", ["y"])

    def test_invalid_options_files_and_optional_import(self):
        for options in (
            {"threads": True},
            {"context": 1},
            {"template": "guess"},
            {"threads": 0},
            {"threads": 513},
        ):
            with self.assertRaises(ValueError):
                GGUFScorer(self.path, **options)
        with self.assertRaises(FileNotFoundError):
            GGUFScorer(self.path.with_name("absent"))
        with (
            patch.dict(sys.modules, {"llama_cpp": None}),
            self.assertRaisesRegex(RuntimeError, "llama-cpp-python"),
        ):
            GGUFScorer(self.path)
        self.path.write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "signature"):
            GGUFScorer(self.path)


class TestTeacherForcing(unittest.TestCase):
    def test_logits_start_at_last_prompt_token_and_continue_across_batches(self):
        backend = _Backend.__new__(_Backend)
        backend.model = SimpleNamespace(ctx=object())
        backend.lib = Mock()
        backend.batch_size = 2
        batch = SimpleNamespace(
            token=[0, 0],
            pos=[0, 0],
            n_seq_id=[0, 0],
            seq_id=[[0], [0]],
            logits=[0, 0],
        )
        backend.lib.llama_batch_init.return_value = batch
        history = []
        predictions = []

        def decode(ctx, b):
            for i in range(b.n_tokens):
                self.assertEqual(b.pos[i], len(history))
                history.append(b.token[i])
            return 0

        def nll(row, target):
            self.assertEqual(batch.logits[row], 1)
            predictions.append((batch.pos[row], target))
            return float(target)

        backend.lib.llama_decode.side_effect = decode
        backend._nll = nll
        self.assertEqual(backend.losses([1, 2, 3, 4], [5, 6, 7]), [5.0, 6.0, 7.0])
        self.assertEqual(history, [1, 2, 3, 4, 5, 6])
        self.assertEqual(predictions, [(3, 5), (4, 6), (5, 7)])
        backend.lib.llama_batch_free.assert_called_once_with(batch)
        backend.lib.llama_decode.side_effect = None
        backend.lib.llama_decode.return_value = -1
        with self.assertRaisesRegex(RuntimeError, "decode"):
            backend.losses([1], [2])
        self.assertEqual(backend.lib.llama_batch_free.call_count, 2)
        self.assertEqual(backend.lib.llama_memory_clear.call_count, 2)
