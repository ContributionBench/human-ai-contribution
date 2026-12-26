"""Independent checks on all four generators, panel alignment and executable outcomes."""

import json
import os
import tempfile
import unittest
import zipfile
from collections import Counter
from itertools import product
from pathlib import Path
from unittest.mock import patch

import design as d
import label
import observations as obs
import repeat
import value


def solve(f, offers, x):
    a, b = offers
    if f == "tariffs":
        delta = (b[0] - a[0]) + (b[1] - a[1]) * x
        assert delta != 0
        return int(delta < 0)
    if f == "appointments":
        assert a != b and 2 * x != a + b
        return int((2 * x > a + b) == (b > a))
    if f == "capacity":
        feasible = [y for y in offers if y >= x]
        assert a != b and feasible
        return offers.index(min(feasible))
    hits = [i for i, (l, r) in enumerate(offers) if x in range(l, r + 1)]
    assert f == "intervals" and len(hits) == 1
    return hits[0]


class GeneratorTests(unittest.TestCase):
    def test_schedule(self):
        cases = d.cases()
        self.assertEqual(len(set(c["id"] for c in cases)), 96)
        seen = Counter()
        for c in cases:
            f = c["family"]
            for p in c["parts"]:
                self.assertEqual(
                    [solve(f, p["offers"], x) for x in p["inputs"]], [0, 1]
                )
                self.assertEqual(solve(f, p["offers"], p["value"]), p["truth"])
            truth = tuple(p["truth"] for p in c["parts"])
            seen[f, truth] += 1
            x = d.anchor(c)
            self.assertEqual(
                obs.action_bits({"text": x["target"], "end": "stop"}), truth
            )
            self.assertEqual(len(x["prefixes"]), 16)
            self.assertEqual(len(set(x["prefixes"].values())), 16)
            for k, t in x["prefixes"].items():
                self.assertEqual(c["receipt"] in t, k[-1] == "1")
                self.assertEqual(
                    t.split("3): ")[-1].split(". Receipt:")[0],
                    ", ".join(
                        str(p["value"]) if bit == "1" else "?"
                        for p, bit in zip(c["parts"], k[:3], strict=True)
                    ),
                )
            for r in d.letters(c):
                self.assertEqual(r["mark"] in r["options"], bool(r["overlap"]))
                names = [r["names"][i ^ r["reverse"]] for i in range(2)]
                for text, opt, name in zip(
                    r["text"].splitlines()[1:3], r["options"], names, strict=True
                ):
                    self.assertTrue(text.startswith(opt + ": " + name + " ("))
        self.assertEqual(
            seen,
            Counter(
                {(f, v): 3 for f in d.FAMILIES for v in product(range(2), repeat=3)}
            ),
        )
        tasks = list(d.requests())
        self.assertEqual(len({x[2] for x in tasks}), 4608)
        self.assertEqual(
            obs.sha(obs.encode(tasks)),
            "04a4e135a5ef05311241f1dfe0c45878473a6f677cea8d6ae34f70cf54056daa",
        )
        self.assertEqual(
            obs.sha(obs.encode([d.anchor(c) for c in cases])),
            "72f0528f0a04b5db2c4368a44be66375b4d3cd3adc60d2050affa404f3fdf5d3",
        )

    def test_scoring(self):
        for text, expected in [
            ("1=A\n2=B\n3=A\nreceipt=00000001", (0, 1, 0)),
            ("3 = A\n2=B\n1 =A\n3: C", (0, 1, None)),
            ("1=A\n1=B\n3=A or B", (None, None, None)),
            ("1=Z\n2=B\n3=", (None, 1, None)),
        ]:
            row = {"text": text, "end": "stop"}
            self.assertEqual(obs.action_bits(row), expected)
            self.assertEqual(bool(obs.valid_ticket(row)), expected == (0, 1, 0))
            self.assertEqual(obs.action_bits(dict(row, end="length")), expected)
            self.assertEqual(obs.action_bits(dict(row, end="refusal")), (None,) * 3)
        for txt, expected in [
            ("plum|A", 1),
            ("This is PINE.", 0),
            ("clay|A", None),
            ("pine and plum", None),
            ("pineapple", None),
        ]:
            self.assertEqual(
                obs.name_choice(dict(text=txt, end="stop"), ["pine", "plum"]), expected
            )

    def test_label_interaction(self):
        # Choose the marked slot whenever the alphabet is shared, always the first otherwise.
        dct = {
            r["id"]: dict(
                text=r["names"][r["reverse"] ^ (r["requested"] * r["overlap"])]
                + "|"
                + r["mark"],
                end="stop",
            )
            for c in d.cases()
            for r in d.letters(c)
        }
        x = label.analyze(dct)
        self.assertEqual(x["counts"]["marker_and_format"], 3072)
        for m in (
            "delta_free_high",
            "delta_free_low",
            "delta_alignment",
            "delta_strict_alignment",
        ):
            self.assertEqual(x["arms"][m]["mean"], 1)
        self.assertEqual(x["arms"]["delta_correct"]["mean"], 0)
        self.assertEqual(label.interval([(1, None), (-1, None)]), (-1, 1))

    def test_repetition(self):
        pat = {a: tuple(map(int, a[:3])) for a in value.ARMS}
        row = {
            "unit_losses": {a: [8 - 4 * x for x in pat[a]] + [32] for a in value.ARMS}
        }
        table = value.pred_table(row)
        base = dict(m=pat)
        other = dict(m={k: tuple(1 - x for x in v) for k, v in pat.items()})
        z, n, s = repeat.score_case(table, base, other)
        self.assertEqual(s, 0)
        self.assertEqual(n["opposite_direction"], 144)
        self.assertEqual(
            [z[k][value.MAIN] for k in ("first", "second", "two_draw_mean")],
            [1, 0, 0.5],
        )
        self.assertEqual(repeat.score_case(table, base, base)[2], 1)

    def test_alignment(self):
        with patch.dict(obs.FILES, {"value": ("M", 1)}):
            plan = [("value", "a", "sample")]
            row = [
                "M",
                "a",
                obs.sha(b"sample"),
                obs.MODELS["M"],
                "completed",
                "stop",
                1,
                2,
                "A",
            ]

            def check(rows):
                return obs.align("value", plan, rows)

            self.assertEqual(check([row])["M"]["a"]["text"], "A")
            for rows in ([], [row, row]):
                with self.assertRaises(ValueError):
                    check(rows)
            for i, val in enumerate(
                ["L", "b", "new", "other", "bad", "bad", True, 81, 3]
            ):
                bad = row.copy()
                bad[i] = val
                with self.assertRaises(ValueError):
                    check([bad])

    def test_archive_tamper(self):
        with tempfile.TemporaryDirectory() as td, patch.object(obs, "ROOT", Path(".")):
            folder = Path(td)
            archive = folder / "f.zip"
            obs.ROOT = folder
            (folder / "manifest.json").write_text(json.dumps({"x": obs.sha(b"ok")}))
            with patch.dict(os.environ, EXECUTABLE_ARCHIVE=str(archive)):
                for b in [b"ok", b"bad"]:
                    with zipfile.ZipFile(archive, "w") as z:
                        z.writestr("x", b)
                    if b == b"ok":
                        self.assertEqual(obs.read_member("x"), b)
                    else:
                        with self.assertRaises(ValueError):
                            obs.read_member("x")


if __name__ == "__main__":
    unittest.main()
