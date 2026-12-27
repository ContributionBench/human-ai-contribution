"""Retrospective contrasts between fixed target and foil continuations."""

from __future__ import annotations

import math
from decimal import Context, Decimal, localcontext

from .core import MAX_UNITS, _summarize, validate_schema, validate_value
from .pair import _check_text, _compare


def _validate(units, parse):
    """Validate and copy the full plan before a callback can run or mutate it."""
    if not isinstance(units, list) or not 1 <= len(units) <= MAX_UNITS:
        raise ValueError(f"Expected a list of 1 to {MAX_UNITS} units.")
    weights, plan = {}, []
    count = 0
    for unit in units:
        if not isinstance(unit, dict) or set(unit) != {"id", "weight", "pairs"}:
            raise ValueError("Each unit needs exactly id, weight and pairs.")
        name, pairs = unit["id"], unit["pairs"]
        if not isinstance(name, str) or name in weights:
            raise ValueError("Unit IDs must be distinct strings.")
        if not isinstance(pairs, list) or not pairs:
            raise ValueError("Each unit needs a nonempty list of pairs.")
        count += len(pairs)
        if count > MAX_UNITS:
            raise ValueError(f"Use at most {MAX_UNITS} pairs across all units.")
        weights[name] = unit["weight"]
        plan.append((name, [parse(pair) for pair in pairs]))
    validate_schema(["prompt"], weights)
    return [(name, float(weights[name]), pairs) for name, pairs in plan]


def _pair(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("Expected a pair in [target, foil] order.")
    return tuple(value)


def _texts(value):
    target, foil = _pair(value)
    _check_text(target, "target")
    _check_text(foil, "foil")
    if target == foil:
        raise ValueError("The target and foil must be different continuations.")
    return target, foil


def _losses(value):
    if not isinstance(value, dict) or set(value) != {"reference", "prompt"}:
        raise ValueError("Each pair needs reference and prompt loss vectors.")
    return {
        key: [validate_value(v, utility=False) for v in _pair(value[key])]
        for key in ("reference", "prompt")
    }


def _probability(logit):
    tail = math.exp(-abs(logit))
    return (1.0 if logit >= 0 else tail) / (1.0 + tail)


def _shift(start, end):
    """Compute sigmoid(end) - sigmoid(start), preserving small tail shifts."""
    lo, hi = sorted((start, end))
    # Factor the larger exponential out of the numerator. The three regimes
    # (both positive, opposite signs, both negative) now use only exp(x <= 0).
    scale = math.exp(min(hi, 0.0) - max(lo, 0.0))
    denominator = (1 + math.exp(-abs(lo))) * (1 + math.exp(-abs(hi)))
    change = scale * -math.expm1(lo - hi) / denominator
    return change if start <= end else -change


def _decimal(value):
    return Decimal(str(value))


def _result(pair):
    a, b = map(_decimal, pair["reference"])
    c, d = map(_decimal, pair["prompt"])
    # The shared reference and prompt endpoints and the two mixed loss pairs.
    start, end = float(b - a), float(d - c)
    target_first, foil_first = float(b - c), float(d - a)
    target = (_shift(start, target_first) + _shift(foil_first, end)) / 2
    foil = (_shift(start, foil_first) + _shift(target_first, end)) / 2
    gains = _summarize([a - c, b - d], [a, b], [1, 1], True)["gains"]
    return {
        **pair,
        "p_reference": _probability(start),
        "p_prompt": _probability(end),
        "contrast": _shift(start, end),
        "target_delta_nats": float(a - c),
        "foil_delta_nats": float(b - d),
        "target_gain": gains[0],
        "foil_gain": gains[1],
        "target_component": target,
        "foil_component": foil,
    }


def _summary(rows, weights):
    """Use the existing H_TR support and pooling policy on target losses."""
    base = [_decimal(row["reference"][0]) for row in rows]
    delta = [b - _decimal(row["prompt"][0]) for b, row in zip(base, rows)]
    original = _summarize(delta, base, weights, True)
    total = sum(weights)
    result = {"pair_count": len(rows)}
    for key in (
        "contrast",
        "p_reference",
        "p_prompt",
        "target_delta_nats",
        "foil_delta_nats",
        "target_component",
        "foil_component",
    ):
        value = sum(w * _decimal(row[key]) for w, row in zip(weights, rows))
        result[key] = float(value / total)
    for key in ("weighted", "coverage", "pooled"):
        result[key] = original[key]
    return result


def contrast_from_losses(units: list[dict]) -> dict:
    """Compare fixed completions from sums of negative log probabilities in nats.

    Each unit has id, weight and a nonempty list of pairs. Each pair contains
    reference and prompt vectors, both in [target, foil] order. The contrast is
    the weighted change in the target's share of the two likelihoods. The
    original H_TR and pooled ratios use target losses alone. See docs/contrast.md.
    """
    plan = _validate(units, _losses)
    # A common integer multiplier splits unit budgets evenly over renderings
    # without rounding a repeating fraction at the 99% H_TR coverage boundary.
    scale = math.lcm(*(len(pairs) for _, _, pairs in plan))
    results, rows, weights = [], [], []
    with localcontext(Context(prec=660)):
        for name, weight, pairs in plan:
            scored = [_result(pair) for pair in pairs]
            changes = [row["contrast"] for row in scored]
            low, high = min(changes), max(changes)
            results.append(
                {
                    "id": name,
                    "weight": weight,
                    **_summary(scored, [Decimal(1)] * len(scored)),
                    "min_contrast": low,
                    "max_contrast": high,
                    "wording_disagreement": low < 0 < high if len(scored) > 1 else None,
                    "pairs": scored,
                }
            )
            rows.extend(scored)
            weights.extend([_decimal(weight) * (scale // len(scored))] * len(scored))
        return {
            **_summary(rows, weights),
            "disagreeing_units": [
                u["id"] for u in results if u["wording_disagreement"]
            ],
            "units": results,
        }


def contrast_htr(reference: str, prompt: str, units: list[dict], scorer) -> dict:
    """Score each [target, foil] rendering under two prompts and aggregate.

    The scorer takes (prompt, [continuation]) and returns one summed loss in
    nats. Continuations are alternatives scored separately, never concatenated.
    Both prompts and all completion texts stay out of the returned report.
    """
    _check_text(reference, "baseline")
    _check_text(prompt, "prompt")
    if not callable(scorer):
        raise TypeError("Expected a callable fixed-answer scorer.")
    if not reference and getattr(scorer, "template", None) == "plain":
        raise ValueError("The plain template needs a nonempty reference prompt.")
    plan = _validate(units, _texts)
    cache = {}

    def score(text):
        if text not in cache:
            before, after, _ = _compare(scorer, reference, prompt, [text])
            cache[text] = (before[0], after[0])
        return cache[text]

    measured = []
    for name, weight, pairs in plan:
        rows = []
        for target, foil in pairs:
            a, c = score(target)
            b, d = score(foil)
            rows.append({"reference": [a, b], "prompt": [c, d]})
        measured.append({"id": name, "weight": weight, "pairs": rows})
    return contrast_from_losses(measured)
