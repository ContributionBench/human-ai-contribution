"""Opt in with CONTRIBUTIONBENCH_TEST_GGUF pointing to a registered Q4_K_M file.

Run from a source checkout with the gguf extra installed. No downloads.
"""

import hashlib
import io
import json
import os
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from contributionbench.cli import main
from contributionbench.generate import GGUFGenerator
from contributionbench.gguf import GGUFScorer

MODEL = os.environ.get("CONTRIBUTIONBENCH_TEST_GGUF")
FIXTURES = Path(__file__).resolve().parents[1] / "contributionbench" / "fixtures"


@unittest.skipUnless(MODEL, "Set CONTRIBUTIONBENCH_TEST_GGUF to a local checkpoint")
class NativeGGUFTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from research.study.unit_archive import MODELS

        cls.path = str(Path(MODEL).expanduser())
        digest = hashlib.sha256()
        with open(cls.path, "rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        registered = {entry[3]: key for key, entry in MODELS.items()}
        if digest.hexdigest() not in registered:
            raise ValueError(
                "Expected a checkpoint listed in research/study/unit_archive.py"
            )
        cls.key = registered[digest.hexdigest()]
        cls.template = "qwen3" if cls.key == "q3" else "chatml"

    def test_teacher_forcing_across_batches_at_context_limit(self):
        from llama_cpp import Llama

        # SmolLM2 encodes the cat character as three byte tokens. In every
        # registered tokenizer, "hello" is one token crossing the unit cut.
        first = 4 if self.key == "smol" else 2
        units = ["猫\nhe", "llo world"]
        prompt = " x" * (132 - first - 2)
        # Use the binding's high-level API as an independent numeric reference
        # for the scorer's sparse logit rows and float64 loss computation.
        reference = Llama(
            model_path=self.path,
            n_ctx=132,
            n_batch=128,
            n_ubatch=128,
            n_threads=2,
            n_threads_batch=2,
            n_gpu_layers=0,
            logits_all=True,
            verbose=False,
        )
        with closing(reference):
            prefix = reference.tokenize(prompt.encode(), add_bos=False)
            target = reference.tokenize("".join(units).encode(), add_bos=False)
            self.assertEqual(len(prefix) + len(target), 132)
            reference.eval(prefix + target[:-1])
            rows = reference.scores[len(prefix) - 1 : reference.n_tokens]
            logp = reference.logits_to_logprobs(rows)
            expected = [-float(logp[i, token]) for i, token in enumerate(target)]

        with GGUFScorer(self.path, template="plain", context=132) as score:
            actual = score(prompt, units)
            self.assertEqual(score.unit_token_counts, (first, 2))
            self.assertEqual(score.crossing_tokens, (first,))
            self.assertAlmostEqual(actual[0], sum(expected[:first]), delta=0.01)
            self.assertAlmostEqual(actual[1], sum(expected[first:]), delta=0.01)
            with self.assertRaisesRegex(ValueError, "exceeding context"):
                score(prompt + " x", units)
            self.assertEqual(score.unit_token_counts, ())
            self.assertEqual(score.crossing_tokens, ())

    def test_exact_trace_and_replay(self):
        def run(*args):
            output, errors = io.StringIO(), io.StringIO()
            with redirect_stdout(output), redirect_stderr(errors):
                status = main(
                    [
                        "run",
                        str(FIXTURES / "case.json"),
                        "--method",
                        "exact",
                        "--json",
                        "-",
                        *args,
                    ]
                )
            self.assertEqual(status, 0, errors.getvalue())
            return json.loads(output.getvalue())

        with TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.json"
            live = run(
                "--model",
                self.path,
                "--template",
                self.template,
                "--context",
                "256",
                "--trace",
                str(trace),
            )
            self.assertEqual(live["evaluations"], 8)
            self.assertEqual(run("--observations", str(trace)), live)
            saved = json.loads(trace.read_text(encoding="utf-8"))

        # Check the large, stable copying effect in all four matched pairs.
        # Quantized CPU kernels can change individual archived losses by >1 nat.
        losses = {row["mask"]: row["losses"]["code"] for row in saved["rows"]}
        for mask, loss in losses.items():
            if mask[1] == "0":
                with_dispatch = mask[0] + "1" + mask[2]
                self.assertGreater(loss - losses[with_dispatch], 15, mask)

    def test_greedy_cap_and_reset(self):
        with GGUFGenerator(
            self.path, template=self.template, context=128, max_tokens=2
        ) as generate:
            answer = generate("Say hello.")
            self.assertTrue(answer.strip())
            self.assertTrue(generate.truncated)
            self.assertNotEqual(generate("Count from 1 to 10."), answer)
            self.assertEqual(generate("Say hello."), answer)
            self.assertTrue(generate.truncated)
