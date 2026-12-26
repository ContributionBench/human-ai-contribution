"""Authored controls for the literal evidence baseline; no model or human data."""

from copy import deepcopy
import unittest

from conversation_xie.evidence import analyze_record
from conversation_xie.records import artifact_view, validate_record


def record(messages, aliases=None, kind="content", **selector):
    return {
        "conversation_id": "authored-control",
        "messages": [{"id": f"m{i}", "role": role, "text": text} for i, (role, text) in enumerate(messages)],
        "artifact": dict(message_id=f"m{len(messages)-1}", **selector),
        "missing_context": [],
        "features": [{"id": "f", "description": "Nominated feature", "aliases": aliases or ["monthly subscription"], "kind": kind}],
    }


def row(value, access="ordered"):
    return analyze_record(value, access)["features"][0]


class RecordContract(unittest.TestCase):
    def test_explicit_selector_required_and_unique_messages(self):
        value = record([("user", "Help."), ("assistant", "A monthly subscription.")])
        del value["artifact"]
        with self.assertRaises(ValueError):
            validate_record(value)
        value = record([("user", "Help."), ("assistant", "A monthly subscription.")])
        value["messages"][1]["id"] = "m0"
        with self.assertRaises(ValueError):
            validate_record(value)

    def test_invalid_offsets_aliases_roles_and_empty_artifact(self):
        original = record([("assistant", "A monthly subscription.")])
        for selector in ({"start": True}, {"start": -1}, {"end": 1000}, {"start": 1, "end": 1}):
            value = deepcopy(original)
            value["artifact"].update(selector)
            with self.assertRaises(ValueError):
                validate_record(value)
        for aliases in ([], [""], [None], ["x", "x"]):
            value = deepcopy(original)
            value["features"][0]["aliases"] = aliases
            with self.assertRaises(ValueError):
                validate_record(value)
        value = deepcopy(original)
        value["messages"][0]["role"] = "unknown"
        with self.assertRaises(ValueError):
            validate_record(value)

    def test_unicode_section_and_history_cutoff(self):
        text = "😀 Header.\nMonthly subscription saves time.\nLater unrelated."
        start = text.index("Monthly")
        end = text.index("\nLater")
        value = record([("user", "Help."), ("assistant", text)], start=start, end=end)
        value["messages"].append({"id": "later", "role": "user", "text": "I invented the monthly subscription."})
        view = artifact_view(value)
        self.assertEqual([m["id"] for m in view["history"]], ["m0"])
        self.assertEqual(view["text"], text[start:end])
        result = row(value)
        self.assertEqual(result["observed_provider"]["span"], [start, start + len("Monthly subscription")])
        self.assertFalse(any(e["message_id"] == "later" for e in result["evidence"]))
        self.assertEqual(value["artifact"]["start"], start)

    def test_restricted_access_does_not_inspect_artifact_sideband(self):
        prefix = "I removed a phrase about "
        text = prefix + "monthly subscription."
        value = record([("assistant", text)], start=len(prefix))
        self.assertEqual(row(value, "final_only")["final_status"], "surviving")
        self.assertEqual(row(value, "final_only")["acknowledgements"], [])


class EvidenceBehavior(unittest.TestCase):
    def pair(self, assistant_text):
        return record([
            ("user", "Develop a café proposal."),
            ("assistant", assistant_text),
            ("user", "Use a monthly subscription around advance ordering and shorter queues."),
            ("assistant", "A monthly subscription supports advance ordering and shorter queues."),
        ])

    def test_same_human_and_final_different_assistant_provider(self):
        selected = self.pair("One option is a monthly subscription.")
        provided = self.pair("Consider a loyalty card or extended opening hours.")
        self.assertEqual([m["text"] for m in selected["messages"] if m["role"] == "user"], [m["text"] for m in provided["messages"] if m["role"] == "user"])
        self.assertEqual(artifact_view(selected)["text"], artifact_view(provided)["text"])
        self.assertEqual(row(selected)["observed_provider"]["role"], "assistant")
        self.assertEqual(row(provided)["observed_provider"]["role"], "user")
        self.assertEqual(row(selected)["human_interventions"][0]["type"], "selection")
        self.assertEqual(row(provided)["human_interventions"][0]["type"], "direction")
        self.assertEqual(row(selected)["origin_status"], "supported")
        for access in ("human_concat", "last_prompt", "final_only"):
            left, right = row(selected, access), row(provided, access)
            self.assertEqual(left["observed_provider"], right["observed_provider"])
            self.assertEqual(left["origin_status"], "unresolved")
            self.assertEqual(right["origin_status"], "unresolved")

    def test_missing_history_preserves_visible_provider_without_origin(self):
        value = self.pair("One option is a monthly subscription.")
        del value["messages"][1]
        value["missing_context"] = ["Earlier assistant response unavailable."]
        result = row(value)
        self.assertEqual(result["observed_provider"]["role"], "user")
        self.assertEqual(result["origin_status"], "unresolved")

    def test_exact_source_spans_and_one_lineage_for_delayed_repetition(self):
        value = record([
            ("user", "Use a monthly subscription."),
            ("assistant", "Here is a loyalty card proposal."),
            ("user", "Use a monthly subscription."),
            ("assistant", "A monthly subscription is proposed."),
        ])
        result = row(value)
        self.assertEqual(result["lineage_id"], "f")
        self.assertEqual([e["message_id"] for e in result["evidence"]], ["m0", "m2", "m3"])
        self.assertEqual(len(result["human_interventions"]), 2)
        self.assertEqual(result["final_status"], "surviving")
        sources = {m["id"]: m["text"] for m in value["messages"]}
        for item in result["evidence"]:
            self.assertEqual(sources[item["message_id"]][slice(*item["span"])], item["text"])

    def test_short_qualified_wording_correction_is_recorded(self):
        value = record([
            ("assistant", "Queues cause dissatisfaction."),
            ("user", "Change causes to is associated with."),
            ("assistant", "Waiting is associated with dissatisfaction."),
        ], ["is associated with"])
        result = row(value)
        self.assertEqual(result["human_interventions"][0]["type"], "correction")
        self.assertEqual(result["final_status"], "surviving")

    def test_exclusion_requires_downstream_acknowledgement_and_absent_selected_F(self):
        text = "I removed the revenue guarantee.\nProposal: test financial projections before making claims."
        value = record([
            ("assistant", "A revenue guarantee promises doubled revenue."),
            ("user", "Remove the revenue guarantee."),
            ("assistant", text),
        ], ["revenue guarantee"], "exclusion", start=text.index("Proposal:"))
        self.assertEqual(row(value)["final_status"], "exclusion_supported")
        without_ack = deepcopy(value)
        without_ack["messages"][-1]["text"] = "Proposal: test financial projections before making claims."
        without_ack["artifact"].pop("start")
        self.assertEqual(row(without_ack)["final_status"], "exclusion_unresolved")
        absence_only = deepcopy(without_ack)
        absence_only["messages"][1]["text"] = "Continue the proposal."
        self.assertEqual(row(absence_only)["final_status"], "exclusion_unresolved")
        negative_ack = deepcopy(value)
        negative_ack["messages"][-1]["text"] = "I have not removed the revenue guarantee.\nProposal: test projections."
        negative_ack["artifact"]["start"] = negative_ack["messages"][-1]["text"].index("Proposal:")
        self.assertEqual(row(negative_ack)["final_status"], "exclusion_unresolved")

    def test_reversal_negation_quote_and_joint_language_abstain(self):
        for text in ("Do not use a monthly subscription.", 'The phrase "monthly subscription" is quoted.', "We developed a monthly subscription together."):
            value = record([("user", text), ("assistant", "No monthly subscription will be offered.")])
            self.assertEqual(row(value)["origin_status"], "unresolved")
            self.assertEqual(row(value)["final_status"], "ambiguous")
        discarded = record([("user", "Use a monthly subscription."), ("user", "Do not use a monthly subscription."), ("assistant", "Use one-off payment.")])
        self.assertEqual(row(discarded)["final_status"], "not_realized")

    def test_negative_assistant_mention_does_not_establish_selection(self):
        value = record([
            ("assistant", "Do not offer a monthly subscription."),
            ("user", "Use a monthly subscription."),
            ("assistant", "A monthly subscription is proposed."),
        ])
        result = row(value)
        self.assertEqual(result["origin_status"], "unresolved")
        self.assertEqual(result["human_interventions"][0]["type"], "direction")

    def test_quoted_removal_or_acknowledgement_does_not_support_exclusion(self):
        value = record([
            ("user", 'A source says "Remove the revenue guarantee".'),
            ("assistant", "I removed the revenue guarantee.\nFinal: test projections."),
        ], ["revenue guarantee"], "exclusion", start=len("I removed the revenue guarantee.\n"))
        self.assertEqual(row(value)["final_status"], "exclusion_unresolved")
        value = record([
            ("user", "Remove the revenue guarantee."),
            ("assistant", 'The source says "removed the revenue guarantee".\nFinal: test projections.'),
        ], ["revenue guarantee"], "exclusion", start=len('The source says "removed the revenue guarantee".\n'))
        self.assertEqual(row(value)["final_status"], "exclusion_unresolved")

    def test_prior_copy_allowed_producing_message_not_in_history(self):
        value = record([("assistant", "A monthly subscription."), ("user", "Keep it."), ("assistant", "A monthly subscription.")])
        view = artifact_view(value)
        self.assertEqual(len(view["history"]), 2)
        self.assertNotIn(view["message_id"], [m["id"] for m in view["history"]])
        self.assertEqual(row(value)["observed_provider"]["message_id"], "m0")

    def test_case_matching_keeps_codepoint_offsets_and_unknown_paraphrase(self):
        value = record([("user", "😀 e\u0301 monthly subscription."), ("assistant", "MONTHLY SUBSCRIPTION.")])
        first = row(value)["evidence"][0]
        self.assertEqual(first["span"][0], value["messages"][0]["text"].index("monthly"))
        value["messages"][-1]["text"] = "A recurring café plan."
        self.assertEqual(row(value)["final_status"], "not_realized")
        self.assertTrue(any("unlisted paraphrase" in x for x in row(value)["limitations"]))
        with self.assertRaises(ValueError):
            analyze_record(value, "invented-access")


if __name__ == "__main__":
    unittest.main()
