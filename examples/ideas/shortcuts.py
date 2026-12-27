"""Post-hoc controls for the frozen v0.4.0 suite. No model calls."""

import json
import re
from collections import Counter

from .check_bridge import review
from .design import FAMILIES, MODELS, cases
from .replay import EVALUATORS, contrast, data


def _template(family, omitted, claim):
    # Keep the order of the parties named in the background, when the
    # candidates differ by party. Hide all other names and quantities.
    if family in ("debtor", "sequence", "winner"):
        names = re.findall(r"\b[A-Z][a-z]+\b", omitted.split(".")[0])
        if names[0] == "There":
            names = names[1:]
        if len(names) != 2:
            raise ValueError("Expected a pair of names in the background.")
        for role, name in zip(("FIRST", "SECOND"), names):
            claim = re.sub(rf"\b{name}\b", role, claim)
    else:
        claim = re.sub(r"\b[A-Z][a-z]+\b", "NAME", claim)
    return re.sub(r"\b\d+\b", "NUMBER", claim)


def _features(family, omitted, claim, marker):
    """No pivot, case index, answer key, partner text or candidate position."""
    stamp = re.search(r"folder is (gray|white) and bears seal (\d+)\.", omitted)
    if not stamp:
        raise ValueError("Missing archived filing note.")
    value = {"none": None, "color": stamp[1], "seal_mod_4": int(stamp[2]) % 4}
    return family, value[marker], _template(family, omitted, claim)


def _examples(wording):
    groups = {family: [] for family in FAMILIES}
    for case in cases():
        omitted = next(a["text"] for a in case["arms"] if a["id"] == "omitted")
        groups[case["family"]].append((omitted, *case["pairs"][wording]))
    if any(len(rows) != 12 for rows in groups.values()):
        raise ValueError("Expected the original twelve cases per family.")
    return groups


def lookup(groups, marker):
    """Train on cases 01-08 in each family and score 09-12 with half credit for ties."""
    table = Counter()
    for family, rows in groups.items():
        for omitted, target, foil in rows[:8]:
            table[_features(family, omitted, target, marker)] += 1
            table[_features(family, omitted, foil, marker)] -= 1

    by_family = {}
    ties = 0
    for family, rows in groups.items():
        credit = 0
        for omitted, target, foil in rows[8:]:
            # Score each string independently. The target index is used only
            # here to grade the resulting ordering.
            a = table[_features(family, omitted, target, marker)]
            b = table[_features(family, omitted, foil, marker)]
            ties += a == b
            credit += 1 if a > b else 0.5 if a == b else 0
        by_family[family] = credit
    return {
        "n": sum(len(rows[8:]) for rows in groups.values()),
        "credit": sum(by_family.values()),
        "ties": ties,
        "by_family": by_family,
    }


def _status(claim, slot):
    if slot == 2:
        return claim["status"]
    vote = claim["reviews"][slot]
    return vote["status"] if vote else "unresolved"


def reviewer_counts(rows, models):
    """Compare the two individual guide slots with the exact agreement rule."""
    codes = {(m, c, key): reply for m, c, key, reply, *_ in rows}
    expected = {
        (m, c["id"], variant + "-" + arm)
        for c in cases()
        for m in models
        for variant in ("left", "right")
        for arm in ("full", "omitted")
    }
    if set(codes) != expected or len(codes) != len(rows):
        raise ValueError("Unexpected, missing or duplicate archived votes.")
    totals = {
        key: {"tp": 0, "fp": 0, "unresolved_true": 0, "unresolved_foil": 0}
        for key in (*models, "agreement")
    }
    for c in cases():
        for j, variant in enumerate(("left", "right")):
            claim = c["pairs"][0][j]
            before, after = [
                review(c, variant, claim, c["arms"][i], codes, models)["claims"][0]
                for i in (-1, 0)
            ]
            for slot, counts in enumerate(totals.values()):
                change = _status(before, slot), _status(after, slot)
                if change == ("untraced", "supported"):
                    counts["fp" if j else "tp"] += 1
                if "unresolved" in change:
                    counts["unresolved_foil" if j else "unresolved_true"] += 1
    return totals


def _common_error():
    losses = data("local-losses.json")
    example = {}
    for model in EVALUATORS:
        row = next(r for r in losses[model]["rows"] if r["id"] == "winner-07")
        scores = contrast(row["pairs"][:1])["units"][0]["pairs"][0]
        example[model] = {
            k: scores[k] for k in ("target_gain", "foil_gain", "contrast")
        }
    return example


def results():
    return {
        "shortcuts": [
            {key: lookup(group, key) for key in ("none", "color", "seal_mod_4")}
            for group in (_examples(0), _examples(1))
        ],
        "luna_terra": reviewer_counts(data("bridge-votes.json"), MODELS[:2]),
        "sol_astra": reviewer_counts(data("bridge-strong.json"), MODELS[2:]),
        "winner-07": _common_error(),
    }


if __name__ == "__main__":
    print(json.dumps(results(), indent=2, sort_keys=True))
