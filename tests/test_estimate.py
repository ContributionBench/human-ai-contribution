"""Offline character estimator checks. Node loads the same script as the browser."""

import json
import math
import shutil
import subprocess
import unittest
from itertools import pairwise
from pathlib import Path

from contributionbench.pair import _passages

NODE = shutil.which("node")
SCRIPT = Path(__file__).resolve().parents[1] / "contributionbench" / "estimate.js"
DRIVER = r"""
require(process.argv[1]);
const cases = JSON.parse(require("fs").readFileSync(0, "utf8"));
const results = cases.map(args => {
  try { return globalThis.estimateInfluence(...args); }
  catch (error) { return {error: error.name, message: error.message}; }
});
process.stdout.write(JSON.stringify(results));
"""


def evaluate(*cases):
    result = subprocess.run(
        [NODE, "-e", DRIVER, str(SCRIPT)],
        text=True,
        encoding="utf-8",
        input=json.dumps(cases),
        capture_output=True,
        check=True,
        timeout=30,
    )
    return json.loads(result.stdout)


def reference(source, output):
    """Count all matching prior events directly, without a rolling n-gram table."""
    source_events = [(source[:i], ch) for i, ch in enumerate(source)]
    history = []
    losses = []
    for i, ch in enumerate(output):
        probability = 1 / 1_112_064
        for width in range(min(i, 5) + 1):
            suffix = output[i - width : i]
            eligible = history if width < 2 else history + source_events
            hits = [value for prefix, value in eligible if prefix.endswith(suffix)]
            probability = (hits.count(ch) + 4 * probability) / (len(hits) + 4)
        losses.append(-math.log(probability))
        history.append((output[:i], ch))
    return losses


@unittest.skipUnless(NODE, "Install Node to exercise the browser estimator")
class EstimateTests(unittest.TestCase):
    def test_matches_independent_conditional_counts(self):
        pairs = [
            ("context abcd! abcdefg", "abc. abcdefg!", "context abe"),
            ("甲方每天送两次。", "每天送两次。\n甲方三次。", "乙方每月送一次。"),
            ("🙂abc🙂", "🙂🙂. abc! 🙂", "🙂a🙂"),
            ("aaaaabaaaaaa", "aaaaaa? aaaaaaaa. aaa", ""),
            (
                "The U.S. President met Dr. Lee.",
                "The U.S. President met Dr. Lee. Use this, e.g. this example.",
                "Use an example.",
            ),
        ]
        for (prompt, output, baseline), actual in zip(
            pairs, evaluate(*pairs), strict=True
        ):
            with self.subTest(output=output):
                self.assertEqual(
                    set(actual), {"baseline_nats", "prompt_nats", "score", "passages"}
                )
                passages = actual["passages"]
                self.assertEqual("".join(p["text"] for p in passages), output)
                for key, source in (
                    ("baseline_nats", baseline),
                    ("prompt_nats", prompt),
                ):
                    losses = reference(source, output)
                    self.assertAlmostEqual(actual[key], math.fsum(losses), places=10)
                    start = 0
                    for p in passages:
                        stop = start + len(p["text"])
                        self.assertAlmostEqual(
                            p[key], math.fsum(losses[start:stop]), places=10
                        )
                        start = stop
                b = actual["baseline_nats"]
                self.assertAlmostEqual(actual["score"], 1 - actual["prompt_nats"] / b)
                self.assertAlmostEqual(
                    actual["score"], math.fsum(p["impact"] for p in passages)
                )
                for p in passages:
                    self.assertEqual(
                        set(p),
                        {"text", "baseline_nats", "prompt_nats", "score", "impact"},
                    )
                    change = p["baseline_nats"] - p["prompt_nats"]
                    self.assertAlmostEqual(p["impact"], change / b)
                    self.assertAlmostEqual(p["score"], change / p["baseline_nats"])

    def test_two_character_context_and_conflicts(self):
        reuse, conflict, same, adverse, decomposed, overlap = evaluate(
            ["🦊A🚍", "🦊A🚍"],
            ["ABX", "ABC"],
            ["事件发生", "事件发生了。", "事件发生"],
            ["ABX", "ABC", "ABC"],
            ["éAB", "e\u0301AB"],
            ["AAB", "ABC"],
        )
        # The first two distinct characters must have the same loss in both
        # conditions. The third has one matching continuation in the prompt.
        prior = 1 / 1_112_064
        first_two = -math.log(prior) - math.log(4 * prior / 5)
        third = 4 * prior / 6
        self.assertAlmostEqual(reuse["baseline_nats"], first_two - math.log(third))
        self.assertAlmostEqual(
            reuse["prompt_nats"], first_two - math.log((1 + 4 * third) / 5)
        )
        self.assertGreater(reuse["score"], 0)
        self.assertLess(conflict["score"], 0)
        self.assertEqual(same["score"], 0)
        self.assertLess(adverse["score"], conflict["score"])
        self.assertEqual(decomposed["passages"][0]["text"], "e\u0301AB")
        self.assertEqual(decomposed["score"], 0)
        self.assertEqual(overlap["score"], 0)

    def test_demo_pairs_and_unrelated_controls(self):
        path = SCRIPT.parent / "fixtures" / "pairs.json"
        examples = json.loads(path.read_text(encoding="utf-8"))
        pairs = [(e["prompt"], e["output"], e.get("baseline", "")) for e in examples]
        results = evaluate(*pairs)
        for (prompt, output, baseline), value in zip(pairs, results, strict=True):
            b = math.fsum(reference(baseline, output))
            c = math.fsum(reference(prompt, output))
            self.assertAlmostEqual(value["score"], 1 - c / b, places=12)
        by_name = {e["name"]: r for e, r in zip(examples, results, strict=True)}
        train = by_name["Train notice"]
        self.assertGreater(train["passages"][0]["score"], 0.8)
        notice = next(e for e in examples if e["name"] == "Train notice")
        wrong = notice["output"].replace("platform 6", "platform 8")
        changed = evaluate([notice["prompt"], wrong])[0]
        self.assertEqual(f"{train['score']:+.1%}", "+57.8%")
        self.assertEqual(f"{changed['score']:+.1%}", "+54.9%")
        self.assertEqual(by_name["Calculation"]["score"], 0)
        self.assertGreater(by_name["Revised brief"]["score"], 0)
        self.assertGreater(by_name["中文示例"]["score"], 0)

        dog = "Today my dog went to the park."
        unrelated, swapped, chinese, copied = evaluate(
            ["The train leaves at 7:15", dog],
            [dog, "".join(p["text"] for p in train["passages"])],
            ["天气晴朗。", "今天就去公园。"],
            ["请在周五下午三点前回复。"] * 2,
        )
        self.assertLess(abs(unrelated["score"]), 0.01)
        self.assertLess(abs(swapped["score"]), 0.05)
        self.assertEqual(chinese["score"], 0)
        self.assertGreater(copied["score"], 0.7)

    def test_too_short_to_observe_a_transition(self):
        short = evaluate(
            ["A", "ABC"],
            ["AB", "ABC"],
            ["ABC", "🦊🦊"],
            ["ABC", "ABC", "ab"],
            ["ABC", "Z"],
        )
        for result in short:
            self.assertEqual(result["error"], "RangeError")
            self.assertIn("at least 3 characters", result["message"])
            self.assertIn("GGUF", result["message"])

    def test_no_lookahead_or_source_retention(self):
        pair = ["private-prompt-123", "Repeat. ", "private-reference-456"]
        short, long, repeated = evaluate(
            pair, [pair[0], pair[1] + "Repeat.", pair[2]], pair
        )
        self.assertEqual(short, repeated)
        for key in ("baseline_nats", "prompt_nats", "score"):
            self.assertEqual(short["passages"][0][key], long["passages"][0][key])
        self.assertNotIn("private-", json.dumps(long))
        self.assertLess(long["passages"][1]["baseline_nats"], short["baseline_nats"])

    def test_boundaries_and_64_passage_limit(self):
        expected = [
            "\n  价格 3.14。\r\n",
            "“是！？” ",
            "e.g. next...\t",
            "🙂\n",
            "最后",
        ]
        many = [f"{i}。\n" for i in range(133)]
        a, b = evaluate(["价格表", "".join(expected)], ["多段文", "".join(many)])
        self.assertEqual([p["text"] for p in a["passages"]], expected)
        cuts = [i * len(many) // 64 for i in range(65)]
        grouped = ["".join(many[i:j]) for i, j in pairwise(cuts)]
        self.assertEqual([p["text"] for p in b["passages"]], grouped)
        self.assertAlmostEqual(sum(p["impact"] for p in b["passages"]), b["score"])

    def test_python_and_browser_passage_parity(self):
        outputs = [
            "1. School opens.\r\n   2. Tuition is waived.\n3. 今天不上课。\n4. 第四点。",
            "1.\nNext.\n 12. A room for 3. Open at 2. Then leave.\n102. Done.",
            "1.5 percent.\u2028\u30002.\u00a0中文。\u00853. Text.",
            "The U.S. President spoke. Markets closed early.",
            "Use this, e.g. this example. Use one line, i.e. keep it short.",
            "Dr. Lee met Prof. J. K. Bell at 4 p.m. sharp. They left at 5 p.m. It rained.",
            "On Jan. 12, J. A. Bell read p. 4. I. Lee read pp. 5-6.",
            "Visit the U.S. Then go to the U.K. Next, see Fig. 3 in vol. 2.",
            "🙂 Mr.\u00a0Lee read v2.1 at example.org. Prices fell 3.14%.\r\n",
            "“她说，‘好！’”\t“Dr. 李说好了。” 结束……\n\nLast line.",
            "etc. More? “U.S.” Yes! See No. 2... Done.",
            "".join("Dr." + br + "Lee. " for br in "\r\n\v\f\x85\u2028\u2029"),
            "Dr. Lee visited the U.S. They returned.\n" * 70,
        ]
        results = evaluate(*[("test", output) for output in outputs])
        for output, result in zip(outputs, results, strict=True):
            with self.subTest(output=output):
                parts = [p["text"] for p in result["passages"]]
                self.assertEqual(parts, _passages(output))
                self.assertEqual("".join(parts), output)
                self.assertLessEqual(len(parts), 64)

    def test_invalid_inputs_and_codepoint_limits(self):
        over = "😀" * 20_001
        bad = [
            ["", "out"],
            ["prompt", ""],
            ["prompt", "  \t"],
            [None, "out"],
            ["prompt", 3],
            ["prompt", "out", None],
            ["prompt", "out", "   "],
            ["prompt", "out\0"],
            ["\ud83d", "out"],
            [over, "out"],
            ["prompt", over],
            ["prompt", "out", over],
        ]
        for result in evaluate(*bad):
            self.assertIn(result["error"], ("TypeError", "RangeError"))
        valid = over[:-1]
        (out,) = evaluate([valid, valid, valid])
        self.assertEqual(out["score"], 0)
        self.assertGreater(out["baseline_nats"], 0)
        self.assertEqual(out["passages"][0]["text"], valid)


if __name__ == "__main__":
    unittest.main()
