"""Offline agreement, partition and loss-screening checks for evidence_htr."""

import json
import unittest
from copy import deepcopy
from decimal import localcontext
from itertools import product
from unittest.mock import Mock, call, patch

from contributionbench.core import analyze
from contributionbench.evidence import evidence_htr, rescore_htr, review_htr
from contributionbench.ideas import trace_ideas


def unit(i, weight=1, before=2, after=1):
    return {
        "id": f"u{i}",
        "text": f"Private claim {i}.",
        "weight": weight,
        "reference_nats": before,
        "prompt_nats": after,
    }


def report(units, codes, prompt="Private source. Second passage."):
    translate = dict(zip("ABCD", "RSPQ"))
    replies = []
    for table in (dict(zip("ABCD", "ABCD")), translate):
        replies.append(
            "\n".join(
                f"{i} {table[code]} {'1' if code in 'AB' else '-'}"
                for i, code in enumerate(codes, 1)
            )
        )
    responses = iter(replies)
    return trace_ideas(
        prompt, [u["text"] for u in units], lambda _: next(responses), batch_size=64
    )


class PartitionTests(unittest.TestCase):
    def test_rescore_preserves_legacy_list_boundaries_and_citations(self):
        parts = ["1. ", "First.\n", "2. ", "Second."]
        reports = []
        for _ in range(2):
            votes = iter(["1 C -\n2 A 2\n3 C -\n4 A 4", "1 P -\n2 R 2\n3 P -\n4 R 4"])
            with patch("contributionbench.ideas._passages", return_value=parts):
                reports.append(trace_ideas("".join(parts), parts, lambda _: next(votes)))
        scorer = Mock(return_value=[1, 2, 3, 4])
        result = rescore_htr(*reports, scorer)
        self.assertEqual(result["prompt_review"], reports[1])
        self.assertEqual(scorer.call_args.args[1], parts)
        reports[0]["sources"][0]["text"] = "1."
        reports[0]["sources"][1]["text"] = " First.\n"
        with self.assertRaisesRegex(ValueError, "boundaries"):
            rescore_htr(*reports, scorer)

    def test_all_16_ordered_transitions_and_core_equivalence(self):
        pairs = list(product("ABCD", repeat=2))
        before, after = zip(*pairs)
        units = [unit(i, i + 1, i + 2, 9) for i in range(16)]
        ref = report(units, before)
        full = report(units, after, "Other source.")
        r = evidence_htr(units, ref, full)
        expected = [
            "already_supported",
            "contradicted",
            "untraced",
            "unresolved",
            "reversal",
            "contradicted",
            "untraced",
            "unresolved",
            "new_support",
            "contradicted",
            "untraced",
            "unresolved",
            "unresolved",
            "unresolved",
            "unresolved",
            "unresolved",
        ]
        self.assertEqual([row["part"] for row in r["units"]], expected)
        self.assertEqual(r["counts"]["unresolved"], 7)
        self.assertAlmostEqual(sum(r["masses"].values()), 1)
        self.assertAlmostEqual(sum(r["parts"].values()), r["weighted"])
        self.assertEqual(r["masses"], r["retained_masses"])
        table = {
            "0": [u["reference_nats"] for u in units],
            "1": [u["prompt_nats"] for u in units],
        }
        weights = {u["id"]: u["weight"] for u in units}
        original = analyze(["field"], weights, table.__getitem__)
        for key in ("weighted", "coverage", "pooled"):
            self.assertEqual(r[key], original[key])
        self.assertEqual([row["gain"] for row in r["units"]], original["gains"])
        for part in set(expected):
            members = [i for i, label in enumerate(expected) if label == part]
            self.assertAlmostEqual(
                r["parts"][part],
                sum((i + 1) * (1 - 9 / (i + 2)) for i in members)
                / sum(weights.values()),
            )
        self.assertNotIn("Private", json.dumps(r, allow_nan=False))
        ref["claims"][0]["sources"].clear()
        self.assertEqual(r["units"][0]["reference_sources"], [1])

    def test_unresolved_never_reallocated_and_signed_changes_remain(self):
        units = [unit(1, 1, 2, 4), unit(2, 3, 2, 1), unit(3, 0, 100, 0)]
        r = evidence_htr(units, report(units, "CCC"), report(units, "ADB"))
        self.assertEqual(r["masses"]["new_support"], 0.25)
        self.assertEqual(r["parts"]["new_support"], -0.25)
        self.assertEqual(r["parts"]["unresolved"], 0.375)
        self.assertEqual(r["parts"]["contradicted"], 0)
        self.assertEqual(r["counts"]["contradicted"], 1)
        self.assertEqual(r["weighted"], 0.125)
        self.assertAlmostEqual(r["pooled"], 1 - 5 / 104)

    def test_incomplete_votes_and_different_batch_sizes(self):
        units = [unit(i) for i in range(4)]
        ref = report(units, "CCCC")
        replies = iter(
            ["1 A 1", "1 R 2", "2 C -", "2 R 1", "", "3 R 1", "4 D -", "4 Q -"]
        )
        full = trace_ideas(
            "A. B.", [u["text"] for u in units], lambda _: next(replies), batch_size=1
        )
        r = evidence_htr(units, ref, full)
        self.assertEqual(r["masses"]["unresolved"], 1)
        self.assertEqual(r["parts"]["unresolved"], 0.5)
        self.assertEqual(r["weighted"], 0.5)
        self.assertEqual(r["coverage"], 1)
        self.assertEqual(r["parts"]["new_support"], 0)

    def test_coverage_boundary_and_no_stable_baseline(self):
        for w in (0, 98, 99):
            units = [unit(1, w), unit(2, 100 - w, 1e-8, 2)]
            r = evidence_htr(units, report(units, "CC"), report(units, "AD"))
            self.assertEqual(r["coverage"], w / 100)
            self.assertEqual(r["retained_masses"]["unresolved"], 0)
            self.assertEqual(r["masses"]["unresolved"], (100 - w) / 100)
            self.assertIsNone(r["units"][1]["gain"])
            self.assertIsNone(r["units"][1]["contribution"])
            if w == 99:
                self.assertEqual(r["parts"]["new_support"], 0.5)
                self.assertEqual(r["weighted"], 0.5)
            else:
                self.assertIsNone(r["weighted"])
                self.assertTrue(all(x is None for x in r["parts"].values()))
                self.assertIsNone(r["units"][0]["contribution"])

    def test_extreme_finite_inputs(self):
        units = [unit(1, 1.6e308, 1.6e308, 8e307), unit(2, 1.6e308, 1.6e308, 0)]
        with localcontext() as ctx:
            ctx.prec = 2
            r = evidence_htr(units, report(units, "CC"), report(units, "AB"))
            self.assertEqual(ctx.prec, 2)
        self.assertEqual(r["parts"]["new_support"], 0.25)
        self.assertEqual(r["parts"]["contradicted"], 0.5)
        units = [unit(1, 1, 1e-7, 1e308)]
        r = evidence_htr(units, report(units, "C"), report(units, "A"))
        self.assertIsNone(r["weighted"])
        self.assertIsNone(r["parts"]["new_support"])
        json.dumps(r, allow_nan=False)


class ValidationTests(unittest.TestCase):
    def test_cli_metadata_is_optional_and_does_not_change_scores(self):
        units = [unit(1)]
        before, after = report(units, "C"), report(units, "A")
        expected = evidence_htr(units, before, after)
        before.update(model="first", usage={"requests": 2})
        after.update(model="first", reviewer_model="second", usage={"by_model": []})
        self.assertEqual(evidence_htr(units, before, after), expected)
        after["unexpected"] = "invalid"
        with self.assertRaises(ValueError):
            evidence_htr(units, before, after)

    def test_inconsistent_reviews_fail_on_either_side(self):
        units = [unit(1), unit(2)]
        good = report(units, "AB")
        for change in [
            lambda r: r.pop("requests"),
            lambda r: r.update(requests=3),
            lambda r: r["counts"].update(supported=True),
            lambda r: r["counts"].update(contradicted=0),
            lambda r: r["sources"][0].update(id=True),
            lambda r: r["sources"][0].update(text="no period "),
            lambda r: r["sources"][0].update(text="\0"),
            lambda r: r["claims"].reverse(),
            lambda r: r["claims"].pop(),
            lambda r: r["claims"][0].update(id=True),
            lambda r: r["claims"][0].update(text="Other claim."),
            lambda r: r["claims"][0].update(status="unrecognized"),
            lambda r: r["claims"][0].update(reason="abstention"),
            lambda r: r["claims"][0].update(sources=[True]),
            lambda r: r["claims"][0].update(sources=[2]),
            lambda r: r["claims"][0]["reviews"].pop(),
            lambda r: r["claims"][0]["reviews"][0].update(status="contradicted"),
            lambda r: r["claims"][0]["reviews"][0].update(sources=[]),
            lambda r: r["claims"][0]["reviews"][0].update(sources=[True]),
            lambda r: r["claims"][0]["reviews"][0].update(sources=[3]),
            lambda r: r["claims"][0]["reviews"][0].update(sources=[1, 1]),
            lambda r: r["claims"][0]["reviews"][0].update(sources=[2, 1]),
        ]:
            bad = deepcopy(good)
            change(bad)
            for a, b in [(good, bad), (bad, good)]:
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    evidence_htr(units, a, b)

    def test_invalid_units_even_on_zero_priority(self):
        units = [unit(1), unit(2, weight=0)]
        good = report(units, "AB")
        for edit in [
            {"weight": -1},
            {"weight": True},
            {"weight": float("nan")},
            {"prompt_nats": 1e309},
            {"reference_nats": -1},
            {"prompt_nats": True},
            {"id": "u1"},
            {"id": "bad id"},
            {"text": " "},
            {"text": "x" * 20000},
            {"unknown": 0},
        ]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                evidence_htr([units[0], {**units[1], **edit}], good, good)
        with self.assertRaises(ValueError):
            evidence_htr([unit(1, 0), unit(2, 0)], good, good)


class ReviewWorkflowTests(unittest.TestCase):
    reference = "Payment was on Friday.\r\nThe amount was withheld."
    prompt = "Payment was on Friday.\r\nThe amount was $40."
    answer = "The amount was $40.\r\nPayment was on Friday."

    def test_teacher_forced_whole_answer_then_two_reviews_and_cli_replay(self):
        events, buffer, weights = [], [0, 0], [3, 1]
        parts = ["The amount was $40.\r\n", "Payment was on Friday."]

        def scorer(context, texts):
            events.append("score")
            self.assertEqual(texts, parts)
            texts.clear()
            weights.clear()
            buffer[:] = [4, 2] if context == self.reference else [2, 3]
            return buffer

        def judge(name, replies):
            answers = iter(replies)

            def predict(request):
                events.append(name)
                return next(answers)

            return predict

        out = review_htr(
            self.reference,
            self.prompt,
            self.answer,
            scorer,
            judge("first", ["1 C -", "2 A 1", "1 A 2", "2 A 1"]),
            reviewer=judge("second", ["1 P -", "2 R 1", "1 R 2", "2 R 1"]),
            weights=weights,
            batch_size=1,
        )
        self.assertEqual(events, ["score", "score"] + ["first", "second"] * 4)
        self.assertEqual(out["weighted"], 0.25)
        self.assertEqual(out["parts"]["new_support"], 0.375)
        self.assertEqual([u["id"] for u in out["units"]], ["claim_1", "claim_2"])
        self.assertEqual([u["weight"] for u in out["units"]], [3, 1])
        self.assertEqual([c["text"] for c in out["reference_review"]["claims"]], parts)
        for key in ("reference_review", "prompt_review"):
            out[key].update(model="judge", reviewer_model="peer", usage={"requests": 4})
        saved = json.loads(json.dumps(out, allow_nan=False))
        local = Mock(side_effect=[[4, 2], [2, 3]])
        with patch(
            "contributionbench.evidence.trace_ideas", side_effect=AssertionError
        ):
            replay = rescore_htr(
                saved["reference_review"], saved["prompt_review"], local, weights=(3, 1)
            )
        self.assertEqual(
            local.call_args_list,
            [call(self.reference, parts), call(self.prompt, parts)],
        )
        saved["prompt_review"]["claims"].clear()
        self.assertEqual(replay, out)

    def test_default_weights_shared_reviewer(self):
        scorer = Mock(side_effect=[[2, 2], [1, 3]])
        judge = Mock(
            side_effect=["1 C -\n2 A 1", "1 P -\n2 R 1", "1 A 2\n2 A 1", "1 R 2\n2 R 1"]
        )
        out = review_htr(self.reference, self.prompt, self.answer, scorer, judge)
        self.assertEqual(judge.call_count, 4)
        self.assertEqual(out["weighted"], 0)
        self.assertEqual(out["parts"]["new_support"], 0.25)
        self.assertEqual(out["parts"]["already_supported"], -0.25)

    def test_preflight_blocks_scorer_and_all_reviews(self):
        scorer, predict = Mock(), Mock()
        for opts in [
            {"weights": [1]},
            {"weights": [0, 0]},
            {"weights": [1, True]},
            {"weights": [1, -1]},
            {"weights": [1, float("inf")]},
            {"weights": "12"},
            {"batch_size": 0},
            {"batch_size": True},
            {"reviewer": "invalid"},
        ]:
            with self.subTest(opts=opts), self.assertRaises((ValueError, TypeError)):
                review_htr(
                    self.reference, self.prompt, self.answer, scorer, predict, **opts
                )
        for args in [
            ("", self.prompt, self.answer),
            (self.reference, " ", self.answer),
            (self.reference, self.prompt, ""),
        ]:
            with self.assertRaises(ValueError):
                review_htr(*args, scorer, predict)
        scorer.assert_not_called()
        predict.assert_not_called()

    def test_token_mismatch_empty_units_and_invalid_loss_stop_before_reviews(self):
        predict = Mock()
        for counts, losses in [
            ([(2, 3), (2, 4)], [[2, 2], [2, 2]]),
            ([(0, 3)], [[2, 2]]),
            ([(2, 3), (2, 3)], [[2, 2], [1, -2]]),
        ]:

            def score(context, texts, counts=counts, losses=losses):
                self.assertEqual(len(texts), 2)
                score.unit_token_counts = counts.pop(0)
                return losses.pop(0)

            with self.assertRaises(ValueError):
                review_htr(self.reference, self.prompt, self.answer, score, predict)
        predict.assert_not_called()

    def test_rescore_checks_both_reports_and_weights_before_scoring(self):
        scorer = Mock()
        full = trace_ideas(self.prompt, self.answer, lambda _: "")
        bad = deepcopy(full)
        bad["claims"][0]["text"] = "Different answer. "
        for a, b in [
            (full, bad),
            (bad, full),
            (None, full),
            (full, {}),
            ({"claims": [None]}, full),
        ]:
            with self.assertRaises(ValueError):
                rescore_htr(a, b, scorer)
        with self.assertRaises(ValueError):
            rescore_htr(full, full, scorer, weights=[0, 0])
        manual = trace_ideas("X.", ["A", "B"], lambda _: "")
        with self.assertRaisesRegex(ValueError, "automatic answer boundaries"):
            rescore_htr(manual, manual, scorer)
        scorer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
