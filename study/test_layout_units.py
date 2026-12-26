"""Offline numerical alignment and sequence identity checks."""

import gzip
import json
import unittest

import layout_units as layout
import unit_archive as u
from test_unit_archive import Fixture, archive_only


class HistoryTests(unittest.TestCase):
    def test_reject_reconvergence(self):
        left = (10, 0, [0], set())
        right = (11, 0, [1], set())
        erroneous_merge = (12, 1, [0, 1], set())
        with self.assertRaises(ValueError):
            layout.histories([left, right, erroneous_merge], 2)
        with self.assertRaises(ValueError):
            layout.histories([(10, 0, [0, 0], set())], 2)
        with self.assertRaises(ValueError):
            layout.histories([(10, 1, [0], set())], 1)

    def test_two_layouts_match_reference(self):
        records = [
            {"target_ids": [3, 4, k + 5], "prefix_ids": {"a": [0, 1], "b": [0, 2]}}
            for k in range(100)
        ]
        for limit in (32, 144):
            verified = layout.audit_fixed(
                {"path_limit": limit, "counts": {"unique_path_positions": 600}}, records
            )
            self.assertEqual(verified, 600)
        paths, _ = u.paths_for(records)
        self.assertEqual([len(u.plan(paths, n)) for n in (32, 144)], [7, 2])
        for bad in (0, 145):
            with self.assertRaises(ValueError):
                u.plan(paths, bad)

    def test_drift_sign(self):
        result = layout.summary([1, 2, 3], [2, 1, 4])
        self.assertEqual(result["mean_absolute"], 1)
        self.assertAlmostEqual(result["signed_change"], 1 / 3)
        self.assertIsNone(layout.summary([1, 1], [1, 2])["pearson"])


@archive_only
class LayoutTests(Fixture):
    def test_replay(self):
        x, y = (layout.read(self.trace(name), self.source) for name in ("q3", "q3_32"))
        fixed = layout.compare(x, y)
        raw = gzip.decompress(self.obs.read_member("local/q3_forks.jsonl.gz"))
        checked = layout.f.panel(self.source, self.trace("q3"))
        branch = layout.branch_diagnostics(x, y, raw, checked)
        opening = layout.opening_diagnostics(
            gzip.decompress(self.obs.read_member("local/q3_generated.jsonl.gz")),
            layout.greedy.schedule(self.source, self.trace("q3")),
        )
        self.assertEqual(opening["one_then_standalone_equals"], 1536)
        self.assertEqual(opening["one_then_canonical_choice"], 0)
        self.assertEqual(fixed["action_histories_checked"], [29184, 29184])
        self.assertEqual(
            fixed["alternate_logit_row_audit"], {"checked": 29184, "mismatched": 0}
        )
        self.assertEqual(branch["forks_verified"], 10752)
        self.assertEqual(
            [row["canonical_choice_mass"]["n"] for row in branch["by_line"]],
            [1536, 3072, 6144],
        )
        self.assertEqual(
            json.loads((u.HERE / "q3_layout.json").read_bytes()),
            {"fixed": fixed, "branch": branch, "opening": opening},
        )


if __name__ == "__main__":
    unittest.main()
