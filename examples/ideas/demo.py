"""Rebuild the eight UI examples from the saved votes and Qwen3 measurements."""

import json
import subprocess
from pathlib import Path

from contributionbench.idea_lab import ideas_html

from .design import MODELS, cases
from .replay import contrast, data, labels, read_claims

TITLES = [
    "Who pays whom?",
    "Finish order",
    "Permit limit",
    "Parcel route",
    "Entry exception",
    "Profit or loss",
    "Gate logic",
    "Cheaper supplier",
]


def make_examples(codes, losses):
    rows = []
    for c, title in zip(list(cases())[::12], TITLES, strict=True):
        sample = {
            k: c[k]
            for k in (
                "id",
                "family",
                "sources",
                "claims",
                "question",
                "choices",
                "arms",
            )
        }
        r = contrast(losses[c["id"]][:1])
        sample["htr"] = {k: r[k] for k in ("weighted", "contrast")}
        sample["title"] = title
        sample["evidence"] = {}
        for m in MODELS:
            sample["evidence"][m] = [
                {k: claim[k] for k in ("status", "sources")}
                for claim in read_claims(c, m, codes)
            ]
        for arm in sample["arms"]:
            arm["replies"] = {m: codes[m, c["id"], arm["id"]] for m in MODELS}
        rows.append(sample)
    # Score the exact text, including separators, with the shipped character predictor.
    code = """require('./contributionbench/estimate.js');
    const cases = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
    for (const c of cases) for (const v of c.claims)
      v.wording = estimateInfluence(c.arms[0].text, v.text).score;
    process.stdout.write(JSON.stringify(cases));"""
    page = subprocess.run(
        ["node", "-e", code],
        input=json.dumps(rows),
        text=True,
        check=True,
        capture_output=True,
        encoding="utf8",
    )
    return {"models": list(MODELS), "cases": json.loads(page.stdout)}


def build():
    return make_examples(
        labels(data("observations.json")),
        {r["id"]: r["pairs"] for r in data("local-losses.json")["q3"]["rows"]},
    )


if __name__ == "__main__":
    Path("contributionbench/fixtures/ideas.json").write_text(
        json.dumps(build(), ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    Path("docs/ideas.html").write_text(ideas_html(), encoding="utf8")
