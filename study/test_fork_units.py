"""Exact action-tree checks with synthetic probabilities and published prompt paths."""

import gzip
import itertools
import json
import math
import unittest

import fork_units as f
import unit_archive as u
from test_unit_archive import Fixture, archive_only


class BranchTests(unittest.TestCase):
    def test_normalize(self):
        a, b = f.normalize([math.log(0.1), math.log(0.3)])
        self.assertAlmostEqual(a, 0.25)
        self.assertAlmostEqual(b, 0.75)
        self.assertEqual(f.normalize([-1000, -1000]), (0.5, 0.5))
        for bad in ([0, 0], [-1], [-1, 1], [-1, float("nan")], [-1, float("-inf")]):
            with self.assertRaises(ValueError):
                f.normalize(bad)

    def test_marginal_matches_enumeration(self):
        conditional = {
            k: q
            for k, q in zip(
                f.PRIORS, (0.1, 0.2, 0.7, 0.4, 0.8, 0.05, 0.35), strict=True
            )
        }
        logp = {
            k: [math.log(p / 5), math.log((1 - p) / 5)] for k, p in conditional.items()
        }
        joint = {
            s: math.prod(
                conditional[s[:i]] if t == "A" else 1 - conditional[s[:i]]
                for i, t in enumerate(s)
            )
            for s in f.TRIPLES
        }
        self.assertAlmostEqual(math.fsum(joint.values()), 1)
        for truth in f.TRIPLES:
            values = f.probabilities(logp, truth)
            for i in range(3):
                marginal = math.fsum(v for k, v in joint.items() if k[i] == "A")
                self.assertAlmostEqual(values["marginal_A"][i], marginal)
                self.assertAlmostEqual(
                    values["truth_prior_A"][i], conditional[truth[:i]]
                )
        with self.assertRaises(ValueError):
            f.probabilities({k: v for k, v in logp.items() if k != "AA"}, "AAA")

    def test_ignore_off_branch_mass(self):
        logp = {k: [math.log(0.03), math.log(0.07)] for k in f.PRIORS}
        for k in ("A", "BB"):
            logp[k] = [x - 40 for x in logp[k]]
        p = f.probabilities(logp, "ABB")
        for v in p["marginal_A"] + p["truth_prior_A"]:
            self.assertAlmostEqual(v, 0.3)


@archive_only
class TreeTests(Fixture):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.checked = f.panel(cls.source, cls.trace("q3"))
        cls.rows, cls.suffixes, cls.digest, cls.fixed = cls.checked

    def test_history_at_every_fork(self):
        # Reconstruct each history via its sequence membership, independently of the route lookup.
        expected = [
            ("".join(k), n) for n in range(3) for k in itertools.product("AB", repeat=n)
        ]
        self.assertEqual([k for k, _ in expected], list(f.PRIORS))
        for start in range(0, len(self.rows), f.GROUP):
            batch = self.rows[start : start + f.GROUP]
            nodes, routes = f.trie(batch, self.suffixes)
            for row, route in zip(batch, routes, strict=True):
                self.assertEqual(len(route), 14)
                for j, (prior, depth) in enumerate(expected):
                    (idx, a), (again, b) = route[2 * j : 2 * j + 2]
                    self.assertEqual(idx, again)
                    self.assertEqual((a, b), (46623, 54526))
                    self.assertEqual(nodes[idx][3], {a, b})
                    sid = nodes[idx][2][0]
                    history = [t for t, _, sids, _ in nodes[: idx + 1] if sid in sids]
                    self.assertEqual(
                        history,
                        row["prompt_ids"]
                        + self.suffixes[prior + "A" * (3 - depth)][: 1 + 3 * depth],
                    )

    def test_receipt(self):
        raw = gzip.decompress(self.obs.read_member("local/q3_forks.jsonl.gz"))
        receipt, _ = f.verify(raw, *self.checked)
        self.assertEqual(receipt, json.loads((u.HERE / f.RECEIPT).read_bytes()))
        self.assertEqual(receipt["source_sha256"], self.digest)
        self.assertEqual(receipt["fixed_sha256"], self.fixed)
        self.assertEqual(receipt["checkpoint_sha256"], u.MODELS["q3"][3])
        self.assertEqual(receipt["rows"], 1536)
        self.assertEqual(receipt["forks"], 10752)
        self.assertEqual(receipt["observed_log_probs"], 21504)
        self.assertEqual(receipt["true_path_comparisons"], 4608)
        self.assertEqual(
            receipt["nodes"], sum(item[2] for item in f.plan(self.rows, self.suffixes))
        )
        self.assertTrue(
            0 <= receipt["mean_abs_logp_drift"] <= receipt["max_abs_logp_drift"]
        )
        for field in ("logp", "marginal_A", "truth_prior_A"):
            self.assertNotIn(field, receipt)


if __name__ == "__main__":
    unittest.main()
