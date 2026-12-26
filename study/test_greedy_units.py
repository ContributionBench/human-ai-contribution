"""Validate greedy stopping and the public receipt without exposing responses."""

import base64
import gzip
import json
import unittest
from typing import ClassVar

import greedy_units as g
import unit_archive as u
from test_unit_archive import Fixture, archive_only


class StopTests(unittest.TestCase):
    row = ("fake.0000", "synthetic", [7, 8])
    parts: ClassVar = {1: b"x", 2: b"\xc3"}

    def item(self, ids, text, complete):
        return {
            "id": self.row[0],
            "prompt_ids": self.row[2],
            "prompt_sha256": u.digest(self.row[1].encode()),
            "generated_ids": ids,
            "logp": [-1] * len(ids),
            "text": text,
            "completed": complete,
            "finish": "eog" if complete else "cap",
        }

    def valid(self, r):
        g.validate_record(r, self.row, {0}, 9, self.parts)

    def test_first_stop_and_cap(self):
        self.valid(self.item([0], "", True))
        self.valid(self.item([1, 0], "x", True))
        self.valid(self.item([1] * g.CAP, "x" * g.CAP, False))
        self.valid(self.item([1] * (g.CAP - 1) + [0], "x" * (g.CAP - 1), True))
        for bad in (
            self.item([0, 0], "", True),
            self.item([1], "x", False),
            self.item([1, 0], "x", False),
            self.item([1] * (g.CAP + 1), "x" * (g.CAP + 1), False),
        ):
            with self.assertRaises(ValueError):
                self.valid(bad)

    def test_partial_bytes(self):
        r = self.item([1] * (g.CAP - 1) + [2], "x" * (g.CAP - 1) + "\ufffd", False)
        raw = b"x" * (g.CAP - 1) + b"\xc3"
        self.valid({**r, "bytes_base64": base64.b64encode(raw).decode()})
        with self.assertRaises(ValueError):
            self.valid({**r, "bytes_base64": "eA=="})

    def test_alignment(self):
        item = self.item([1, 0], "x", True)
        for edit in (
            {"prompt_ids": [8, 7]},
            {"prompt_sha256": "bad"},
            {"id": "wrong"},
            {"text": "altered"},
            {"generated_ids": [9, 0]},
            {"logp": [-1, 0.1]},
            {"logp": [-1]},
            {"finish": "cap"},
        ):
            with self.assertRaises(ValueError):
                self.valid({**item, **edit})


@archive_only
class ReceiptTests(Fixture):
    def test_greedy_receipt(self):
        rows, digest, fixed = g.schedule(self.source, self.trace("q3"))
        raw = gzip.decompress(self.obs.read_member("local/q3_generated.jsonl.gz"))
        meta, compact = g.verify(raw, rows, digest, fixed)
        self.assertEqual(compact, self.obs.read_member("local/q3_replies.json"))
        self.assertEqual(
            meta, json.loads((u.HERE / "q3_greedy_receipt.json").read_bytes())
        )
        self.assertEqual(meta["checkpoint_sha256"], u.MODELS["q3"][3])
        self.assertEqual(meta["source_sha256"], digest)
        self.assertEqual(meta["fixed_sha256"], fixed)
        self.assertEqual(meta["sampling"], "greedy_full_vocab")
        self.assertEqual((meta["rows"], meta["prompt_ids_verified"]), (1536, 1536))
        self.assertEqual(meta["eog"] + meta["capped"], len(rows))
        self.assertEqual((meta["cap"], meta["sequences"]), (g.CAP, g.GROUP))
        self.assertNotIn("text", meta)
        self.assertNotIn("generated_ids", meta)
        self.assertNotIn("piece_base64", meta)
        self.assertEqual(len(list(g.groups(rows))), 12)
        for group in g.groups(rows):
            nodes, _ = u.trie([(t, [0]) for _, _, t in group])
            self.assertLessEqual(len(nodes) + g.GROUP * (g.CAP - 1), meta["context"])


if __name__ == "__main__":
    unittest.main()
