"""Recompute the routing lab from the packed, recorded responses."""

import hashlib
import io
import json
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from contributionbench.blocks import PromptBlocks
from contributionbench.cases import parse_json
from contributionbench.cli import main
from contributionbench.lab import lab_html, routing_data

MODELS = ("gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra")
MASKS = ("11", "10", "01", "00")
CODES = {"M": "MAPLE", "P": "PINE", "R": "RIVER"}


def answers(case, mask, model):
    column = MODELS.index(model) * 2
    return [CODES[code] for code in case["outcomes"][mask][1][column : column + 2]]


def passes(cases, mask, models=MODELS):
    return sum(
        answer == case["expected"]
        for case in cases
        for model in models
        for answer in answers(case, mask, model)
    )


class LabTests(unittest.TestCase):
    def setUp(self):
        self.data = routing_data()
        self.cases = {case["id"]: case for case in self.data["cases"]}
        self.dev = [self.cases[f"a{i:02}"] for i in range(8)]
        self.verify = [self.cases[f"a{i:02}"] for i in range(8, 20)]
        self.pairs = [self.cases[f"b{i:02}"] for i in range(24)]
        self.controls = [self.cases[f"b{i:02}"] for i in range(24, 28)]

    def test_archived_settings_and_response_coverage(self):
        raw = files("contributionbench").joinpath("fixtures", "routing.json")
        self.assertEqual(parse_json(raw.read_text(encoding="utf-8")), self.data)
        # Pin the archive independently of file indentation and newline style.
        packed = json.dumps(self.data, ensure_ascii=False, separators=(",", ":"))
        self.assertEqual(
            hashlib.sha256(packed.encode()).hexdigest(),
            "e377a00eb4f99f7fefce488bd14fccbdd9ae57c787836398981212999ed37690",
        )
        self.assertEqual(tuple(self.data["options"]), MODELS)
        settings = [("none", 80), ("none", 80), ("low", 256), ("low", 384)]
        for model, (effort, cap) in zip(MODELS, settings, strict=True):
            self.assertEqual(
                self.data["options"][model],
                {
                    "store": False,
                    "reasoning": {"effort": effort},
                    "max_output_tokens": cap,
                },
            )
        self.assertEqual(len(self.cases), 48)
        self.assertEqual(len(self.data["cases"]), 48)
        labels, tokens, counts = Counter(), 0, Counter()
        for split, cases in [
            ("development", self.dev),
            ("verification", self.verify),
            ("pair", self.pairs),
            ("control", self.controls),
        ]:
            masks = MASKS if split in ("development", "verification") else (*MASKS, "C")
            for case in cases:
                self.assertEqual(case["split"], split)
                self.assertIn(case["expected"], CODES.values())
                self.assertEqual(set(case["outcomes"]), set(masks))
                for size, responses in case["outcomes"].values():
                    self.assertGreater(size, 0)
                    self.assertEqual(len(responses), 8)
                    labels.update(responses)
                    counts[split] += len(responses)
                    tokens += size * len(responses)
        self.assertEqual(
            counts,
            {"development": 256, "verification": 384, "pair": 960, "control": 160},
        )
        self.assertEqual(sum(counts.values()), 1760)
        self.assertEqual(labels, {"M": 665, "P": 919, "R": 176})
        self.assertEqual(tokens, 174176)

    def test_sizes_and_token_savings(self):
        templates = self.data["templates"]
        self.assertEqual(
            {k: len(v) for k, v in templates.items()},
            {"11": 448, "10": 394, "01": 240, "00": 186, "C": 270},
        )
        savings = {"11": 0, "10": 15, "01": 43, "00": 58, "C": 39}
        for case in self.cases.values():
            recorded = case["outcomes"]
            for mask, (size, _) in recorded.items():
                self.assertEqual(recorded["11"][0] - size, savings[mask])

    def test_frozen_mask_and_verification_losses(self):
        for mask, dev, verify in [
            ("11", 64, 96),
            ("10", 64, 96),
            ("01", 64, 43),
            ("00", 32, 79),
        ]:
            self.assertEqual(passes(self.dev, mask), dev)
            self.assertEqual(passes(self.verify, mask), verify)
        for models in [MODELS, *((m,) for m in MODELS)]:
            perfect = [
                m
                for m in MASKS
                if passes(self.dev, m, models) == len(self.dev) * 2 * len(models)
            ]
            self.assertEqual(
                min(perfect, key=lambda m: len(self.data["templates"][m])), "01"
            )
        self.assertEqual(
            [passes(self.verify, "01", [m]) for m in MODELS], [11, 10, 12, 10]
        )
        self.assertEqual(
            [
                passes(group, "01")
                for group in [self.verify[:4], self.verify[4:9], self.verify[9:]]
            ],
            [32, 3, 8],
        )
        self.assertEqual(
            [c["id"] for c in self.verify if passes([c], "01") < 8],
            [f"a{i}" for i in range(12, 19)],
        )
        self.assertEqual(sum(c["expected"] == "PINE" for c in self.verify), 9)

    def test_matched_pairs_require_both_answers_in_both_repeats(self):
        pairs = list(zip(self.pairs[::2], self.pairs[1::2], strict=True))
        for left, right in pairs:
            self.assertEqual((left["expected"], right["expected"]), ("PINE", "MAPLE"))
        for mask, expected, total in [
            ("11", [9, 12, 12, 12], 220),
            ("10", [10, 12, 12, 12], 221),
            ("01", [0, 1, 2, 3], 150),
            ("00", [0, 1, 0, 0], 131),
            ("C", [8, 11, 12, 12], 217),
        ]:
            scores = [
                sum(passes(pair, mask, [model]) == 4 for pair in pairs)
                for model in MODELS
            ]
            self.assertEqual(scores, expected)
            self.assertEqual(passes(self.controls, mask), 32)
            self.assertEqual(passes(self.pairs + self.controls, mask), total)
        self.assertEqual(self.cases["b00"]["outcomes"]["01"][1], "MMMMMMMM")
        self.assertEqual(self.cases["b01"]["outcomes"]["01"][1], "MMMMMMMM")
        changes = []
        for case in self.pairs + self.controls:
            for model in MODELS:
                before = answers(case, "11", model)
                after = answers(case, "10", model)
                for i, (a, b) in enumerate(zip(before, after, strict=True), 1):
                    if (a == case["expected"]) != (b == case["expected"]):
                        changes.append((case["id"], model, i, b == case["expected"]))
        self.assertEqual(
            changes,
            [
                ("b13", MODELS[0], 1, True),
                ("b19", MODELS[0], 2, True),
                ("b20", MODELS[0], 2, False),
            ],
        )

    def test_html_embeds_full_fixture_once(self):
        page = lab_html()
        payload = json.dumps(
            self.data, ensure_ascii=True, separators=(",", ":")
        ).replace("<", r"\u003c")
        self.assertNotIn("__ROUTING__", page)
        self.assertEqual(page.count(payload), 1)
        with patch(
            "contributionbench.lab.routing_data",
            return_value={"label": "</script><script>bad()"},
        ):
            page = lab_html()
        self.assertNotIn("</script><script>bad()", page)
        self.assertIn(r"\u003c/script>\u003cscript>bad()", page)

    def test_init_projects_exact_inputs_and_scores(self):
        with (
            TemporaryDirectory() as tmp,
            patch(
                "contributionbench.optimize_cli.client_for",
                side_effect=AssertionError("Replay must stay offline"),
            ),
        ):
            root = Path(tmp) / "routing"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(main(["lab", "--init", str(root)]), 0)
            blocks = PromptBlocks.from_json(
                (root / "blocks.json").read_text(encoding="utf-8")
            )
            self.assertEqual(blocks.locked, ("task",))
            self.assertEqual(blocks.fields, ("rule", "example"))
            cases = [
                parse_json(line)
                for line in (root / "cases.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(len(cases), 20)
            for source, case in zip(self.dev + self.verify, cases, strict=True):
                self.assertEqual(case["id"], source["id"])
                self.assertEqual(
                    case["split"], "dev" if source in self.dev else "verify"
                )
                self.assertEqual(case["expected"], {"route": source["expected"]})
                for mask in MASKS:
                    self.assertEqual(
                        blocks.prompt(mask) + "\n" + case["input"],
                        self.data["templates"][mask]
                        + self.data["suffix"].format(ticket=source["ticket"]),
                    )
            for model in MODELS:
                trace = parse_json(
                    (root / (model + ".json")).read_text(encoding="utf-8")
                )
                self.assertEqual(
                    (trace["model"], trace["repeats"], trace["max_masks"]),
                    (model, 2, 4),
                )
                expected = [
                    {
                        "id": case["id"],
                        "mask": mask,
                        "repeat": repeat,
                        "scores": {"route": int(answer == case["expected"])},
                    }
                    for case in self.dev + self.verify
                    for mask in sorted(MASKS)
                    for repeat, answer in enumerate(answers(case, mask, model), 1)
                ]
                self.assertEqual(trace["rows"], expected)
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(io.StringIO()):
                self.assertEqual(
                    main(
                        [
                            "optimize",
                            str(root / "blocks.json"),
                            "--tests",
                            str(root / "cases.jsonl"),
                            "--observations",
                            str(root / (MODELS[-1] + ".json")),
                            "--json",
                            "-",
                        ]
                    ),
                    0,
                )
            result = parse_json(out.getvalue())
            self.assertEqual(
                (result["mask"], result["status"], result["evaluations"]),
                ("01", "rejected", 112),
            )
            self.assertEqual(result["verify"]["score"], 10 / 24)
