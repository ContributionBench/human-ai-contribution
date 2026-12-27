"""Bundle the offline Idea Lab with the installed evidence protocol and results."""

import json
from importlib.resources import files

from .ideas import _CODES, _GUIDES, _RULES


def _read(path):
    return files("contributionbench").joinpath(path).read_text(encoding="utf-8")


def _js(value):
    return json.dumps(
        value, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")


def manual_script():
    # Use the identical passage and abbreviation rules as the wording calculator.
    source = _read("estimate.js")
    start = source.index("  const MAX_CHARS")
    part = source[start : source.index("  function check(")]
    part += source[
        source.index("  function internalPeriod(") : source.index(
            "  function estimateInfluence("
        )
    ]
    protocol = {"codes": _CODES, "guides": _GUIDES, "rules": _RULES}
    return (
        _read("review.js")
        .replace("//PASSAGE_SPLITTER//", part)
        .replace("//IDEA_PROTOCOL//", _js(protocol))
    )


def ideas_html():
    template = _read("ideas.html")
    data = json.loads(_read("fixtures/ideas.json"))
    corrections = json.loads(_read("fixtures/corrections.json"))
    return (
        template.replace("//IDEA_MANUAL//", manual_script())
        .replace("//IDEA_DATA//", _js(data))
        .replace("//IDEA_CORRECTIONS//", _js(corrections))
    )
