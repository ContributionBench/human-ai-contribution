"""Standard-library tests for the teacher-forced unit archive and replay."""

import json
import math
import os
import tempfile
import unittest
from copy import deepcopy
from itertools import product
from pathlib import Path

import unit_archive as u

EXPECTED = "72f0528f0a04b5db2c4368a44be66375b4d3cd3adc60d2050affa404f3fdf5d3"
MASKS = {"".join(bits) for bits in product("01", repeat=4)}


class UnitTests(unittest.TestCase):
    def test_chat_template(self):
        msg = "Line 1\nLast?"
        exact = "<|im_start|>user\nLine 1\nLast?<|im_end|>\n<|im_start|>assistant\n"
        self.assertEqual(u.prompt(msg, "smol"), exact)
        self.assertEqual(u.prompt(msg, "q25"), exact)
        self.assertEqual(u.prompt(msg, "q3"), exact + "<think>\n\n</think>\n\n")

    def test_last_byte_crosses_and_skips(self):
        a = u.align(["A", "B;", "XY", "Z."], [b"AB", b";X", b"YZ", b"."])
        self.assertEqual(a["byte_offsets"], [[0, 2], [2, 4], [4, 6], [6, 7]])
        self.assertEqual(a["unit_index"], [1, 2, 3, 3])
        self.assertEqual(a["unit_token_counts"], [0, 1, 1, 2])
        self.assertEqual(a["crossing_tokens"], [0, 1, 2])
        self.assertEqual(
            u.aggregate([1.0, 2.0, 0.1, 0.2], a["unit_index"], 4), [0, 1, 2, 0.3]
        )
        b = u.align(["A", "B", "C"], [b"ABC"])
        self.assertEqual((b["unit_index"], b["crossing_tokens"]), ([2], [0]))
        self.assertEqual(
            u.align(["A\n", "B."], [b"A", b"\n", b"B."])["unit_index"], [0, 0, 1]
        )
        with self.assertRaises(ValueError):
            u.align(["A.", "B"], [b"A", b"B"])

    def test_bad_losses(self):
        for value in [float("nan"), float("inf"), -1.0, 1.123456789, True]:
            with self.assertRaises(ValueError):
                u.aggregate([value], [0], 1)
        with self.assertRaises(ValueError):
            u.aggregate([1], [1], 1)
        with self.assertRaises(ValueError):
            u.aggregate([1, 2], [0], 1)

    def test_source_contract(self):
        sample = {
            "id": "e",
            "target": "1=A\n",
            "units": ["1=A", "\n"],
            "prefixes": {"base": "user", "other": "alternate"},
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.json"
            for bad in (
                [sample, sample],
                [{**sample, "target": "0"}],
                [{**sample, "units": ["1=A\n", ""]}],
                [{**sample, "prefixes": {"x": "<|im_end|>"}}],
            ):
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    u.inputs(path)
            path.write_text(json.dumps([sample]))
            digest, rows = u.inputs(path)
            self.assertEqual(rows, [sample])
            self.assertEqual(digest, u.digest(path.read_bytes()))
            with self.assertRaises(ValueError):
                u.unique([("same", 1), ("same", 2)])

    def test_duplicate_routes_and_next_token(self):
        records = [
            {"target_ids": [3, 5, 7], "prefix_ids": {"b": [2, 4], "a": [2, 6]}},
            {"target_ids": [3, 5, 7], "prefix_ids": {"a": [2, 4]}},
            {"target_ids": [3, 5, 8], "prefix_ids": {"a": [2, 4]}},
            {"target_ids": [3], "prefix_ids": {"x": [2, 4]}},
        ]
        paths, refs = u.paths_for(records)
        self.assertEqual(len(paths), 4)
        i = paths.index(((2, 4), (3, 5, 7)))
        self.assertEqual(refs[i], [(0, "b"), (1, "a")])
        nodes, routes = u.trie(paths)
        for sid, ((prefix, target), route) in enumerate(
            zip(paths, routes, strict=True)
        ):
            seq = [
                (idx, t, pos)
                for idx, (t, pos, sids, _) in enumerate(nodes)
                if sid in sids
            ]
            self.assertEqual(tuple(t for _, t, _ in seq), prefix + target[:-1])
            self.assertEqual([p for _, _, p in seq], list(range(len(seq))))
            self.assertEqual(
                [idx for idx, _ in route], [idx for idx, _, _ in seq[len(prefix) - 1 :]]
            )
            self.assertEqual([t for _, t in route], list(target))
            for idx, t in route:
                self.assertIn(t, nodes[idx][3])
        self.assertEqual(nodes[routes[i][-1][0]][3], {7, 8})

    def test_batch_limits(self):
        many = [((i,), (3,)) for i in range(145)]
        self.assertEqual(u.plan(many), [[0, 144, 144, 144], [144, 145, 1, 1]])
        with self.assertRaises(ValueError):
            list(u.pack([((1,) * 3072, (3, 4))]))


HAS_ARCHIVE = bool(os.environ.get("EXECUTABLE_ARCHIVE"))
archive_only = unittest.skipUnless(
    HAS_ARCHIVE, "set EXECUTABLE_ARCHIVE to verify private observations"
)


class Fixture(unittest.TestCase):
    """Rebuild the exact anchors without a checkout copy. Never unpack private text."""

    @classmethod
    def setUpClass(cls):
        import design
        import observations

        cls.obs = observations
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.work = Path(temporary.name)
        cls.source = cls.work / "anchors.json"
        cls.source.write_bytes(
            observations.encode([design.anchor(c) for c in design.cases()])
        )
        cls.digest, cls.rows = u.inputs(cls.source)

    @classmethod
    def trace(cls, model):
        path = cls.work / (model + ".jsonl.gz")
        if not path.exists():
            path.write_bytes(cls.obs.read_member("traces/" + model + ".jsonl.gz"))
        return path


class ArchiveTests(Fixture):
    def test_source(self):
        self.assertEqual(self.digest, EXPECTED)
        self.assertEqual(len(self.rows), 96)
        for item in self.rows:
            self.assertEqual(set(item["prefixes"]), MASKS)
            self.assertEqual(len(item["units"]), 4)
            self.assertEqual("".join(item["units"]), item["target"])

    @archive_only
    def test_archives(self):
        for model in ("q3", "q25", "smol"):
            with self.subTest(model=model):
                header, records = u.read(self.trace(model), self.source)
                self.assertEqual(header["model"], model)
                self.assertEqual(header["counts"]["paths"], 1536)
                self.assertEqual(header["counts"]["unique_paths"], 1536)
                for record, item in zip(records, self.rows, strict=True):
                    self.assertEqual(set(record["unit_losses"]), MASKS)
                    lengths = list(map(len, item["units"]))
                    expected = [k for k, n in enumerate(lengths) for _ in range(n)]
                    self.assertEqual(
                        record["unit_index"],
                        [expected[stop - 1] for _, stop in record["byte_offsets"]],
                    )
                    for name, values in record["losses"].items():
                        self.assertEqual(len(record["unit_losses"][name]), 4)
                        for k, observed in enumerate(record["unit_losses"][name]):
                            nll = math.fsum(
                                v
                                for v, i in zip(
                                    values, record["unit_index"], strict=True
                                )
                                if i == k
                            )
                            self.assertAlmostEqual(observed, nll, places=10)
                        self.assertAlmostEqual(
                            math.fsum(record["unit_losses"][name]),
                            math.fsum(values),
                            places=10,
                        )

    @archive_only
    def test_corruption(self):
        info, records = u.read(self.trace("q3"), self.source)

        def reject(header, rows):
            with self.assertRaises(ValueError):
                u.check(header, rows, self.digest, self.rows)

        reject(info, list(reversed(records)))
        reject({**info, "source_sha256": "bad"}, records)
        reject({**info, "checkpoint_sha256": "bad"}, records)
        for mutate in (
            lambda r: r["byte_offsets"][0].__setitem__(0, 1),
            lambda r: r["unit_index"].__setitem__(0, 3),
            lambda r: r["unit_losses"]["0000"].__setitem__(0, 999),
            lambda r: r["losses"]["1111"].pop(),
            lambda r: r["prefix_ids"]["0000"].pop(),
            lambda r: r["target_ids"].pop(),
        ):
            row = deepcopy(records[0])
            mutate(row)
            reject(info, [row, *records[1:]])


if __name__ == "__main__":
    unittest.main()
