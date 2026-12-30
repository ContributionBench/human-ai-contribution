"""Stress controls for archived examples. No inference or network access."""

import unittest
from unittest.mock import patch

from examples.ideas import shortcuts as audit
from examples.ideas.design import MODELS, cases
from examples.ideas.replay import data


class ShortcutsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = audit.results()

    def test_source_blind_claim_order_and_permutation_control(self):
        result = self.report["claim_order"]
        self.assertEqual((result["training_triples"], result["held_out_triples"]), (48, 48))
        self.assertEqual(result["original"], {
            "correct": 144, "n": 144, "grounded": 96, "needs_citation": 96,
        })
        shuffled = result["all_orders"]
        self.assertEqual(shuffled["n"], 864)
        self.assertEqual(shuffled["correct"] * 3, shuffled["n"])

    def test_original_shortcuts_and_negative_control(self):
        for wording in self.report["shortcuts"]:
            for key, credit, ties in (
                ("none", 16, 32),
                ("color", 30, 4),
                ("seal_mod_4", 32, 0),
            ):
                scores = wording[key]
                self.assertEqual(scores["n"], 32)
                self.assertEqual((scores["credit"], scores["ties"]), (credit, ties))
                self.assertEqual(sum(scores["by_family"].values()), credit)
            self.assertEqual(wording["color"]["by_family"]["parity"], 2)

    def test_lookup_uses_only_omitted_context_and_unordered_strings(self):
        # Remove the key, question, full facts, and all identifiers.
        minimal = [
            {
                "family": c["family"],
                "arms": [{"id": "omitted", "text": c["arms"][-1]["text"]}],
                "pairs": c["pairs"],
            }
            for c in cases()
        ]
        with patch.object(audit, "cases", return_value=minimal):
            group = audit._examples(0)
        self.assertEqual(audit.lookup(group, "seal_mod_4")["credit"], 32)
        # Reversing only the held-out truth must reverse every non-tied grade.
        # Pairing both directions at fixed nuisance values yields half credit.
        for rows in group.values():
            mirrored = [(text, b, a) for text, a, b in rows[8:]]
            rows[8:] = mirrored
        self.assertEqual(audit.lookup(group, "seal_mod_4")["credit"], 0)
        self.assertEqual(audit.lookup(group, "color")["credit"], 2)
        for rows in group.values():
            rows.extend([(text, b, a) for text, a, b in rows[8:]])
        for marker in ("none", "color", "seal_mod_4"):
            paired = audit.lookup(group, marker)
            self.assertEqual(paired["credit"], paired["n"] / 2)

    def test_single_reviewer_selection_and_deferral(self):
        for name, keys, outcomes in (
            (
                "luna_terra",
                MODELS[:2],
                ((54, 5, 21, 22), (89, 4, 0, 0), (52, 1, 43, 43)),
            ),
            (
                "sol_astra",
                MODELS[2:],
                ((96, 0, 0, 1), (95, 0, 0, 0), (95, 0, 1, 1)),
            ),
        ):
            for key, expected in zip((*keys, "agreement"), outcomes):
                row = self.report[name][key]
                self.assertEqual(
                    (
                        row["tp"],
                        row["fp"],
                        row["unresolved_true"],
                        row["unresolved_foil"],
                    ),
                    expected,
                )
            paired = self.report[name]["agreement"]
            archive = data("bridge-results.json")[name]
            self.assertEqual(
                paired["tp"], archive["true"]["transitions"]["new_support"]
            )
            self.assertEqual(
                paired["fp"], archive["reversal"]["transitions"].get("new_support", 0)
            )

    def test_no_missing_duplicate_or_substituted_responses(self):
        rows = data("bridge-votes.json")
        for broken in (rows[:-1], rows + rows[:1], rows[1:] + rows[-1:]):
            with self.assertRaises(ValueError):
                audit.reviewer_counts(broken, MODELS[:2])

    def test_shared_false_support_agrees_on_correct_source_ids(self):
        example = next(c for c in cases() if c["id"] == "winner-07")
        codes = {(m, c, k): reply for m, c, k, reply, *_ in data("bridge-votes.json")}
        text = example["pairs"][0][1]
        self.assertEqual(text, "Nettle is cheaper than Moss for this order.")
        for i, status, refs in ((-1, "untraced", []), (0, "supported", [1, 2])):
            result = audit.review(example, "right", text, example["arms"][i], codes)
            claim = result["claims"][0]
            self.assertEqual((claim["status"], claim["sources"]), (status, refs))
        for scores in self.report["winner-07"].values():
            self.assertGreater(scores["foil_gain"], scores["target_gain"])
            self.assertGreater(scores["target_gain"], 0)
            self.assertLess(scores["contrast"], 0)
