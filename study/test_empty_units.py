"""The blank-message control retains all target IDs and punctuation."""

import gzip
import json
import unittest

import empty_units as e
import unit_archive as u
from test_unit_archive import Fixture, archive_only


class EmptyTests(unittest.TestCase):
    def test_wrapper(self):
        plain = "<|im_start|>user\n<|im_end|>\n<|im_start|>assistant\n"
        self.assertEqual(u.prompt("", "q3"), plain + "<think>\n\n</think>\n\n")
        self.assertEqual(u.prompt("", "q25"), plain)
        self.assertEqual(u.prompt("", "smol"), plain)

    def test_shared_prefix(self):
        nodes, routes = e.group(
            [{"target_ids": tokens} for tokens in ([5, 6, 7], [5, 6, 9], [7, 8])],
            [1, 2],
        )
        self.assertEqual(len(nodes), 5)
        self.assertEqual(routes[0][:2], routes[1][:2])
        self.assertEqual(nodes[1][3], {5, 7})
        self.assertEqual(nodes[3][3], {7, 9})


@archive_only
class ReceiptTests(Fixture):
    def test_empty_baseline(self):
        fixed = {m: u.read(self.trace(m), self.source) for m in e.MODELS}
        raw = gzip.decompress(self.obs.read_member("local/empty.jsonl.gz"))
        receipt, units = e.verify(raw, self.source, fixed)
        self.assertEqual(receipt, json.loads((u.HERE / e.RECEIPT).read_bytes()))
        self.assertEqual(sum(v["positions"] for v in receipt["models"].values()), 5856)
        for m in e.MODELS:
            self.assertEqual(list(units[m]), [row["id"] for row in self.rows])
            self.assertTrue(all(len(v) == 4 and min(v) >= 0 for v in units[m].values()))
        header, *rows = map(json.loads, raw.splitlines())
        rows[0]["target_ids"].pop()
        corrupted = b"\n".join(json.dumps(r).encode() for r in [header, *rows])
        with self.assertRaises(ValueError):
            e.verify(corrupted, self.source, fixed)


if __name__ == "__main__":
    unittest.main()
