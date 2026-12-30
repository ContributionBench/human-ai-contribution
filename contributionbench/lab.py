"""Bundle an interactive offline replay or initialize a local routing project."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

from .blocks import _DIRECTIVE, _REQUIRED, _TASK, PromptBlocks
from .project import make_trace

_ROUTES = {"P": "PINE", "M": "MAPLE", "R": "RIVER"}


def routing_data():
    return json.loads(
        files("contributionbench")
        .joinpath("fixtures", "routing.json")
        .read_text(encoding="utf-8")
    )


def lab_html():
    page = files("contributionbench").joinpath("lab.html").read_text(encoding="utf-8")
    data = json.dumps(routing_data(), ensure_ascii=True, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    # JavaScript's word boundary is ASCII-based. Translate the CLI's Unicode
    # word boundaries around each English cue before embedding the patterns.
    cues = [
        cue.pattern.replace(r"\b", r"(?<![\p{L}\p{N}_])", 1).replace(
            r"\b", r"(?![\p{L}\p{N}_])"
        )
        for cue in (_REQUIRED, _DIRECTIVE, _TASK)
    ]
    patterns = json.dumps(cues).replace("<", r"\u003c")
    return page.replace("__LOCK_CUES__", patterns).replace("__ROUTING__", data)


def init_project(path: Path):
    data = routing_data()
    t = data["templates"]
    blocks = PromptBlocks.from_dict(
        {
            "blocks": [
                {"id": "task", "text": t["00"], "locked": True},
                {"id": "rule", "text": t["10"][len(t["00"]) :], "locked": False},
                {"id": "example", "text": t["01"][len(t["00"]) :], "locked": False},
            ]
        }
    )
    cases = []
    for c in data["cases"]:
        if c["split"] in ("development", "verification"):
            cases.append(
                {
                    "id": c["id"],
                    "split": "dev" if c["split"] == "development" else "verify",
                    "input": data["suffix"]
                    .format(ticket=c["ticket"])
                    .removeprefix("\n"),
                    "expected": {"route": c["expected"]},
                }
            )
    path.mkdir()

    def write(name, obj):
        (path / name).write_text(
            json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    write("blocks.json", blocks.to_dict())
    (path / "cases.jsonl").write_text(
        "".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8"
    )
    for i, model in enumerate(data["options"]):
        rows = []
        for case in data["cases"]:
            if case["split"] not in ("development", "verification"):
                continue
            for mask, (_, observed) in case["outcomes"].items():
                for repeat in (1, 2):
                    ok = _ROUTES[observed[2 * i + repeat - 1]] == case["expected"]
                    rows.append(
                        {
                            "id": case["id"],
                            "mask": mask,
                            "repeat": repeat,
                            "scores": {"route": int(ok)},
                        }
                    )
        write(model + ".json", make_trace(blocks, cases, model, 2, 4, rows))
    (path / "README.md").write_text(
        """# Replay the routing example

Run in this directory with ContributionBench 0.4.3 installed.

```sh
contributionbench optimize blocks.json --tests cases.jsonl --observations gpt-6.3-astra.json --html report.html --markdown review.md
```

The four saved model traces support every combination of two optional blocks. The optimizer chooses on eight development tickets and checks the frozen cut against the original on twelve more. It should reject the example-only prompt. The matched pairs in the browser are a separate follow-up.

Change the observations file to try a different model. Edit a copy of the blocks and cases for new work. Old traces will fail the fingerprint check after edits. Use --model gpt-6.3-astra --budget 5 in place of --observations and its file to preview costs without submitting anything.
""",
        encoding="utf-8",
    )
