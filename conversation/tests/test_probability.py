"""Finite-model controls, not model observations or human attribution gold."""
import copy
import json
import math
import unittest

from conversation_xie.probability import (
    BinaryArtifactModel,
    artifact_logloss,
    exact_shapley_two,
    xie_ratio,
)


def event(event_id, role="human"):
    return {"id": event_id, "role": role}


class FixedArtifactProbabilityTests(unittest.TestCase):
    def test_independent_probability_matches_product_reference(self):
        result = artifact_logloss({"claim": .2, "structure": .7}, {"claim": 1, "structure": 0})
        self.assertEqual(result["status"], "available")
        self.assertAlmostEqual(result["probability"], .2 * .3)
        self.assertAlmostEqual(result["nll"], -math.log(.2 * .3))

    def test_finite_distribution_normalizes_for_each_declared_prefix(self):
        model = BinaryArtifactModel({"x": .2, "y": .8}, {"h": {"x": .6}, "a": {"y": .3}})
        path = model.score_path([event("h"), event("a", "assistant")], {"x": 1, "y": 1})
        for prefix in path["prefix_states"]:
            distribution = model.enumerate_artifacts(prefix["state"])
            self.assertEqual(len(distribution), 4)
            self.assertAlmostEqual(math.fsum(r["probability"] for r in distribution), 1)

    def test_deterministic_distribution_is_valid_but_impossible_artifact_is_unavailable(self):
        model = BinaryArtifactModel({"x": 0, "y": 1}, {})
        distribution = model.enumerate_artifacts()
        self.assertEqual(math.fsum(r["probability"] for r in distribution), 1)
        possible = artifact_logloss({"x": 0, "y": 1}, {"x": 0, "y": 1})
        impossible = artifact_logloss({"x": 0, "y": 1}, {"x": 1, "y": 1})
        self.assertEqual(possible["nll"], 0)
        self.assertEqual(impossible["status"], "unavailable")
        self.assertIsNone(impossible["nll"])
        self.assertEqual(impossible["reason"], "IMPOSSIBLE_ARTIFACT")
        self.assertEqual(impossible["impossible_features"], ["x"])

    def test_probability_underflow_does_not_mean_impossible_target(self):
        result = artifact_logloss({"x": 1e-200, "y": 1e-200}, {"x": 1, "y": 1})
        self.assertEqual(result["status"], "available")
        self.assertGreater(result["nll"], 0)
        self.assertEqual(result["probability"], 0)
        self.assertTrue(result["probability_underflow"])

    def test_one_turn_reduces_to_pair_xie_on_identical_events(self):
        model = BinaryArtifactModel({"claim": .2}, {"u1": {"claim": .7}})
        result = model.score_path([event("u1", "user")], {"claim": 1}, artifact_id="final-1")
        reference = (-math.log(.2) + math.log(.7)) / -math.log(.2)
        self.assertAlmostEqual(result["pair_score"]["value"], reference)
        self.assertAlmostEqual(result["human_subtotal"], reference)
        self.assertAlmostEqual(result["all_roles_total"], reference)
        self.assertEqual(result["artifact_id"], "final-1")
        self.assertEqual(result["prefix_states"][-1]["event_id"], "u1")

    def test_all_roles_telescope_with_single_fixed_denominator(self):
        model = BinaryArtifactModel({"f": .1}, {
            "h1": {"f": .2}, "a1": {"f": .3}, "t1": {"f": .15}, "h2": {"f": .8},
        })
        result = model.score_path([
            event("h1"), event("a1", "assistant"), event("t1", "tool"), event("h2"),
        ], {"f": 1})
        nll = [-math.log(p) for p in (.1, .2, .3, .15, .8)]
        expected = [(a - b) / nll[0] for a, b in zip(nll, nll[1:])]
        for actual, reference in zip(result["increments"], expected):
            self.assertAlmostEqual(actual["value"], reference)
        self.assertAlmostEqual(result["human_subtotal"], expected[0] + expected[3])
        self.assertAlmostEqual(result["all_roles_total"], (nll[0] - nll[-1]) / nll[0])
        self.assertAlmostEqual(math.fsum(result["role_subtotals"].values()), result["all_roles_total"])
        self.assertAlmostEqual(result["telescoping_residual"], 0)

    def test_human_subtotal_can_exceed_one_with_assistant_negative_increment(self):
        model = BinaryArtifactModel({"f": .1}, {"a": {"f": .001}, "h": {"f": .5}})
        result = model.score_path([event("a", "assistant"), event("h")], {"f": 1})
        self.assertGreater(result["human_subtotal"], 1)
        self.assertLess(result["role_subtotals"]["assistant"], 0)
        self.assertLess(result["pair_score"]["value"], 1)
        self.assertAlmostEqual(result["all_roles_total"], result["pair_score"]["value"])

    def test_adverse_human_increment_remains_signed(self):
        result = BinaryArtifactModel({"f": .8}, {"h": {"f": .2}}).score_path([event("h")], {"f": 1})
        self.assertLess(result["human_subtotal"], 0)
        self.assertAlmostEqual(result["human_subtotal"], (math.log(.2) - math.log(.8)) / -math.log(.8))

    def test_repeated_explicit_state_update_adds_zero(self):
        model = BinaryArtifactModel({"f": .1}, {"h1": {"f": .8}, "h2": {"f": .8}})
        result = model.score_path([event("h1"), event("h2")], {"f": 1})
        self.assertEqual(result["increments"][1]["value"], 0)
        self.assertEqual(result["human_subtotal"], result["increments"][0]["value"])

    def test_analyst_declared_irrelevant_event_adds_zero(self):
        model = BinaryArtifactModel({"f": .1}, {"relevant": {"f": .6}, "irrelevant": {}})
        original = model.score_path([event("relevant")], {"f": 1})
        padded = model.score_path([event("relevant"), event("irrelevant")], {"f": 1})
        self.assertEqual(original["human_subtotal"], padded["human_subtotal"])
        self.assertEqual(padded["increments"][-1]["value"], 0)

    def test_discarded_human_direction_exposes_non_survival_of_path_subtotal(self):
        model = BinaryArtifactModel({"f": .1}, {"h": {"f": .8}, "discard": {"f": .1}})
        result = model.compare_schedules(
            [event("h"), event("discard", "assistant")], [event("discard", "assistant")], {"f": 1},
            intervention="Remove the first human direction in this toy schedule.",
            downstream_policy="Assistant discard event sets f to .1 under either schedule.",
        )
        self.assertGreater(result["factual_path"]["human_subtotal"], 0)
        self.assertAlmostEqual(result["factual_path"]["pair_score"]["value"], 0)
        self.assertEqual(result["toy_artifact_probability_effect"], 0)

    def test_order_changes_role_accounting_even_with_same_terminal_state(self):
        model = BinaryArtifactModel({"f": .1}, {"h": {"f": .4}, "a": {"f": .4}})
        human_first = model.score_path([event("h"), event("a", "assistant")], {"f": 1})
        assistant_first = model.score_path([event("a", "assistant"), event("h")], {"f": 1})
        self.assertEqual(human_first["pair_score"], assistant_first["pair_score"])
        self.assertGreater(human_first["human_subtotal"], 0)
        self.assertEqual(assistant_first["human_subtotal"], 0)

    def test_unavailable_intermediate_prefix_is_retained_despite_recovered_final(self):
        model = BinaryArtifactModel({"f": .2}, {"h": {"f": 0}, "a": {"f": .8}})
        result = model.score_path([event("h"), event("a", "assistant")], {"f": 1})
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["unavailable_prefixes"], [1])
        self.assertEqual(result["prefix_states"][1]["reason"], "IMPOSSIBLE_ARTIFACT")
        self.assertEqual(result["prefix_states"][-1]["status"], "available")
        self.assertIsNone(result["human_subtotal"])
        self.assertTrue(all(i["value"] is None for i in result["increments"]))
        self.assertEqual(result["pair_score"]["status"], "available")

    def test_impossible_final_does_not_become_zero_contribution(self):
        result = BinaryArtifactModel({"f": .2}, {"h": {"f": 0}}).score_path([event("h")], {"f": 1})
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["human_subtotal"])
        self.assertIsNone(result["pair_score"]["value"])

    def test_zero_baseline_is_unavailable_but_zero_conditional_is_valid(self):
        unavailable = BinaryArtifactModel({"f": 1}, {"h": {"f": .8}}).score_path([event("h")], {"f": 1})
        available = BinaryArtifactModel({"f": .2}, {"h": {"f": 1}}).score_path([event("h")], {"f": 1})
        self.assertEqual(unavailable["reason"], "ZERO_BASELINE_LOSS")
        self.assertIsNone(unavailable["human_subtotal"])
        self.assertEqual(available["pair_score"]["value"], 1)

    def test_empty_observed_history_has_zero_available_gain(self):
        result = BinaryArtifactModel({"f": .3}, {}).score_path([], {"f": 1})
        self.assertEqual(result["human_subtotal"], 0)
        self.assertEqual(result["all_roles_total"], 0)
        self.assertEqual(result["pair_score"]["value"], 0)

    def test_changing_designated_artifact_changes_scored_target(self):
        model = BinaryArtifactModel({"f": .2}, {"h": {"f": .8}})
        adopted = model.score_path([event("h")], {"f": 1}, artifact_id="adopted")
        absent = model.score_path([event("h")], {"f": 0}, artifact_id="absent")
        self.assertGreater(adopted["human_subtotal"], 0)
        self.assertLess(absent["human_subtotal"], 0)
        self.assertNotEqual(adopted["artifact_id"], absent["artifact_id"])

    def test_probability_inputs_reject_nonfinite_non_numeric_and_out_of_range(self):
        for probability in (-.1, 1.1, math.nan, math.inf, True, "0.5"):
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                BinaryArtifactModel({"f": probability}, {})

    def test_artifact_requires_complete_explicit_binary_vector(self):
        model = BinaryArtifactModel({"f": .5}, {})
        for outcomes in ({}, {"other": 1}, {"f": 2}, {"f": .5}, {"f": "1"}, {"f": 1.0}):
            with self.subTest(outcomes=outcomes), self.assertRaises(ValueError):
                model.score_path([], outcomes)

    def test_event_ids_and_roles_cannot_silently_lose_context(self):
        model = BinaryArtifactModel({"f": .5}, {"h": {}})
        for events in ([event("unknown")], [event("h"), event("h")], [{"id": "h"}],
                       [event("h", "unknown")], [{"id": "h", "role": "human", "text": "extra"}]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                model.score_path(events, {"f": 1})

    def test_update_must_name_existing_artifact_feature(self):
        with self.assertRaises(ValueError):
            BinaryArtifactModel({"f": .5}, {"h": {"unknown": .3}})

    def test_result_is_serializable_and_states_do_not_alias(self):
        model = BinaryArtifactModel({"f": .2}, {"h": {"f": .8}})
        result = model.score_path([event("h")], {"f": 1})
        json.dumps(result, allow_nan=False)
        result["prefix_states"][0]["state"]["f"] = .9
        self.assertEqual(result["prefix_states"][-1]["state"]["f"], .8)
        self.assertEqual(model.base_probabilities["f"], .2)

    def test_input_tables_are_copied(self):
        base, updates = {"f": .2}, {"h": {"f": .8}}
        model = BinaryArtifactModel(base, updates)
        base["f"] = .9
        updates["h"]["f"] = .1
        result = model.score_path([event("h")], {"f": 1})
        self.assertEqual(result["prefix_states"][0]["state"]["f"], .2)
        self.assertEqual(result["prefix_states"][-1]["state"]["f"], .8)

    def test_ratio_invalid_or_overflowing_values_are_unavailable(self):
        for b, c in ((None, 1), (1, None), (0, 1), (-1, 1), (1, -1), (math.inf, 1),
                     (True, 1), (5e-324, 744)):
            with self.subTest(b=b, c=c):
                self.assertEqual(xie_ratio(b, c)["status"], "unavailable")
                self.assertIsNone(xie_ratio(b, c)["value"])


class ExplicitToyPolicyTests(unittest.TestCase):
    def test_assistant_mediation_differs_from_immediate_human_likelihood_gain(self):
        model = BinaryArtifactModel({"f": .1}, {
            "human_direction": {}, "assistant_adopts_direction": {"f": .8},
            "assistant_without_direction": {"f": .1},
        })
        result = model.compare_schedules(
            [event("human_direction"), event("assistant_adopts_direction", "assistant")],
            [event("assistant_without_direction", "assistant")], {"f": 1},
            intervention="Remove the human direction from the stipulated toy policy.",
            downstream_policy="Assistant uses probability .8 with the direction and .1 without it; no later humans.",
        )
        self.assertEqual(result["factual_path"]["human_subtotal"], 0)
        self.assertAlmostEqual(result["toy_artifact_probability_effect"], .7)
        self.assertGreater(result["fixed_artifact_nll_contrast"], 0)
        self.assertEqual(result["counterfactual_schedule"], [event("assistant_without_direction", "assistant")])

    def test_selection_of_assistant_option_is_not_inferred_as_human_origin(self):
        model = BinaryArtifactModel({"subscription": .1}, {
            "assistant_introduces": {"subscription": .7}, "human_selects": {},
        })
        result = model.score_path([
            event("assistant_introduces", "assistant"), event("human_selects"),
        ], {"subscription": 1})
        self.assertEqual(result["human_subtotal"], 0)
        self.assertGreater(result["role_subtotals"]["assistant"], 0)
        # The toy has no provenance judge; the event's meaning was authored by us.
        self.assertEqual(result["evidence_class"], "analyst_authored_probabilistic_toy")

    def test_counterfactual_requires_intervention_and_downstream_policy(self):
        model = BinaryArtifactModel({"f": .5}, {})
        for intervention, policy in (("", "fixed"), ("remove", ""), ("remove", None)):
            with self.subTest(intervention=intervention, policy=policy), self.assertRaises(ValueError):
                model.compare_schedules([], [], {"f": 1}, intervention=intervention, downstream_policy=policy)


class FiniteCoalitionTests(unittest.TestCase):
    @staticmethod
    def game(kind):
        empty, a, b, both = frozenset(), frozenset({"h1"}), frozenset({"h2"}), frozenset({"h1", "h2"})
        # Each coalition declares a Bernoulli distribution, not an annotation.
        probabilities = {empty: .1, a: .8 if kind == "OR" else .1,
                         b: .8 if kind == "OR" else .1, both: .8}
        return {coalition: artifact_logloss({"f": p}, {"f": 1})["probability"]
                for coalition, p in probabilities.items()}

    def test_or_redundancy_splits_signed_total_without_double_counting(self):
        result = exact_shapley_two(self.game("OR"), ["h1", "h2"], empty_baseline=self.game("OR")[frozenset()])
        self.assertAlmostEqual(result["allocations"]["h1"], .35)
        self.assertAlmostEqual(result["allocations"]["h2"], .35)
        self.assertAlmostEqual(result["total_gain"], .7)
        self.assertAlmostEqual(result["efficiency_residual"], 0)

    def test_and_synergy_splits_joint_gain_despite_zero_singletons(self):
        game = self.game("AND")
        self.assertEqual(game[frozenset({"h1"})], game[frozenset()])
        result = exact_shapley_two(game, ["h1", "h2"], empty_baseline=game[frozenset()])
        self.assertAlmostEqual(result["allocations"]["h1"], .35)
        self.assertAlmostEqual(result["allocations"]["h2"], .35)
        self.assertAlmostEqual(result["efficiency_residual"], 0)

    def test_formula_matches_independent_permutation_marginals(self):
        game = {frozenset(): 5, frozenset({"human"}): 4,
                frozenset({"assistant"}): 8, frozenset({"human", "assistant"}): 6}
        result = exact_shapley_two(game, ["human", "assistant"], empty_baseline=5)
        reference = {"human": [], "assistant": []}
        for order in (("human", "assistant"), ("assistant", "human")):
            coalition = frozenset()
            for player in order:
                enlarged = coalition | {player}
                reference[player].append(game[enlarged] - game[coalition])
                coalition = enlarged
        for player, margins in reference.items():
            self.assertEqual(result["allocations"][player], sum(margins) / len(margins))
        self.assertLess(result["allocations"]["human"], 0)
        self.assertEqual(math.fsum(result["allocations"].values()), game[frozenset({"human", "assistant"})] - 5)

    def test_requires_complete_game_and_matching_explicit_baseline(self):
        game = self.game("OR")
        with self.assertRaises(ValueError):
            exact_shapley_two(game, ["h1", "h2"], empty_baseline=0)
        incomplete = copy.copy(game)
        del incomplete[frozenset({"h2"})]
        with self.assertRaises(ValueError):
            exact_shapley_two(incomplete, ["h1", "h2"], empty_baseline=.1)
        with self.assertRaises(ValueError):
            exact_shapley_two(game, ["h1", "h1"], empty_baseline=.1)


if __name__ == "__main__":
    unittest.main()
