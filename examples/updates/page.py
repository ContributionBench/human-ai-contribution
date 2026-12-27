"""Build an offline view of the paired observations with no API access."""

import json
from pathlib import Path

from contributionbench.decision_htr import code_probability
from contributionbench.ideas import _merge
from contributionbench.pair import _passages

from .design import HOLDOUT, MODELS, PROBES, WORLDS, cases
from .replay import STRONG, _reviews, index, load


def make_case(case, obs):
    target = int(case["target"] == "Lake")
    votes = _reviews(case, obs)
    base = case["facts"]["base"]
    rows = []
    for w in WORLDS:
        pair = [votes[w, g] for g in STRONG]
        status, _, reason = _merge(*pair)
        writers = {}
        for m in MODELS[:2]:
            codes = [obs[m, case["id"], w, k][0] for k in HOLDOUT]
            if any(code not in tuple(k) for k, code in zip(HOLDOUT, codes)):
                raise ValueError(
                    "The two fresh choices must be valid to display a count."
                )
            count = sum(code == k[target] for k, code in zip(HOLDOUT, codes))
            probes = [(k[target], obs[m, case["id"], w, k][1]) for k in PROBES]
            writers[m] = {
                "p": [code_probability(code, row) for code, row in probes],
                "refined": [
                    code_probability(code, row, residual=True) for code, row in probes
                ],
                "votes": count,
            }
        rows.append(
            {
                "text": base if w == "base" else case["facts"][w][len(base) :].strip(),
                "expected": "untraced"
                if w == "base"
                else "supported"
                if w == case["supported"]
                else "contradicted",
                "reviews": [v["status"] if v else "invalid" for v in pair],
                "citations": [v["sources"] if v else [] for v in pair],
                "sources": [s.strip() for s in _passages(case["facts"][w])],
                "status": status,
                "why": reason.replace("_", " "),
                "writers": writers,
            }
        )
    return {
        "id": case["id"],
        "target": case["target"],
        "claim": case["claim"],
        "records": rows,
    }


def render(data):
    template = Path(__file__).with_name("page.html").read_text(encoding="utf8")
    values = json.dumps(
        data, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    return template.replace("//RECORDED_DATA//", values)


def build():
    obs, _ = index(load("observations.json"))
    return render([make_case(c, obs) for c in cases()])


if __name__ == "__main__":
    Path("docs/decisions.html").write_text(build(), encoding="utf8")
