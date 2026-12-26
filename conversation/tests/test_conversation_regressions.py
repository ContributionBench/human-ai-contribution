"""Synthetic, dependency-free regression controls."""
import unittest

from conversation_xie.evidence import analyze_record
from conversation_xie.probability import BinaryArtifactModel


def record(messages, kind="exclusion", aliases=("guarantee",), **selector):
    return {
        "conversation_id": "synthetic",
        "messages": [{"id": str(i), "role": role, "text": msg}
                     for i, (role, msg) in enumerate(messages)],
        "artifact": dict(message_id=str(len(messages) - 1), **selector),
        "features": [dict(id="f", description="A guarantee", kind=kind, aliases=list(aliases))],
    }


def status(messages, **kwargs):
    return analyze_record(record(messages, **kwargs))["features"][0]["final_status"]


class Scope(unittest.TestCase):
    def test_unseen_adjacent_characters_do_not_change_results(self):
        for mode in ("last_prompt", "human_concat", "final_only"):
            rows = []
            for text in (" guarantee.", " guarantees", "xguarantee!"):
                obj = record([("assistant", text)], kind="content", start=1, end=10)
                rows.append(analyze_record(obj, mode)["features"][0])
            self.assertEqual([row["final_status"] for row in rows], ["surviving"] * 3)
            self.assertEqual(rows[0], rows[1])
            self.assertEqual(rows[1], rows[2])
            self.assertEqual(rows[0]["evidence"][0]["span"], [1, 10])

    def test_overlapping_sideband_cannot_hide_selected_alias(self):
        text = "😀 revenue guarantee"
        self.assertEqual(status([("assistant", text)], kind="content",
                                aliases=["revenue guarantee", "guarantee"],
                                start=text.index("guarantee")), "surviving")


class Exclusion(unittest.TestCase):
    remove = ("user", "Remove the guarantee.")
    done = ("assistant", "I removed the guarantee.")
    final = ("assistant", "Next steps.")

    def test_negated_and_compound_requests(self):
        for request in ("Do not remove the guarantee.", "Never remove the guarantee.",
                        "Remove the price and keep the guarantee.", "Remove the guarantee?"):
            with self.subTest(request=request):
                self.assertEqual(status([("user", request), self.done, self.final]), "exclusion_unresolved")

    def test_denial_promise_wrong_object_and_question(self):
        for ack in ("I haven't removed the guarantee.", "I removed the price and kept the guarantee.",
                    "The guarantee will be removed.", "If I removed the guarantee, would that help?",
                    "I removed the guarantee?", "The guarantee may be removed."):
            with self.subTest(ack=ack):
                self.assertEqual(status([self.remove, ("assistant", ack), self.final]), "exclusion_unresolved")

    def test_superseded_or_stale_ack(self):
        for turn in (("user", "Keep the guarantee."), ("user", "Restore the guarantee."),
                     self.remove, ("assistant", "I restored the guarantee.")):
            with self.subTest(turn=turn):
                self.assertEqual(status([self.remove, self.done, turn, self.final]), "exclusion_unresolved")

    def test_positive_controls_and_renewed_exclusion(self):
        for request in ("Please remove the guarantee.", "Omit guarantee.", "Do not include a guarantee."):
            for ack in ("I removed the guarantee.", "The guarantee has been removed.",
                        "Removed the guarantee.", "We've excluded that guarantee."):
                self.assertEqual(status([self.remove, self.done, ("user", "Keep the guarantee."),
                                         ("user", request), ("assistant", ack), self.final]), "exclusion_supported")

    def test_presence_overrides_ack(self):
        self.assertEqual(status([self.remove, self.done, ("assistant", "A guarantee.")]), "ambiguous")


class Probability(unittest.TestCase):
    def effect(self, base, changed, outcomes):
        model = BinaryArtifactModel(base, {"a": changed})
        return model.compare_schedules([], [{"role": "user", "id": "a"}], outcomes,
                                       intervention="switch", downstream_policy="preserve")

    def test_small_signed_difference_near_one(self):
        for sign in (1, -1):
            left, right = (1e-25, 2e-25) if sign == 1 else (2e-25, 1e-25)
            result = self.effect({"x": left}, {"x": right}, {"x": 0})
            self.assertAlmostEqual(result["toy_artifact_probability_effect"] / 1e-25, sign)
            self.assertFalse(result["probability_effect_underflow"])

    def test_both_tiny_is_unavailable(self):
        result = self.effect({"x": 1e-250, "y": 1e-250}, {"x": 1e-240}, {"x": 1, "y": 1})
        self.assertTrue(result["probability_effect_underflow"])
        self.assertIsNone(result["toy_artifact_probability_effect"])

    def test_impossible_event_is_zero_probability(self):
        result = self.effect({"x": 0}, {"x": .5}, {"x": 1})
        self.assertEqual(result["toy_artifact_probability_effect"], -.5)
