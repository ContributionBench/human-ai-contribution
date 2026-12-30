"""Measure an update's effect on one fixed outcome, swapping response labels."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable

from .core import validate_value
from .pair import _check_text

LABELS = ("KV", "VK")
FLOOR = 0.01


def plan_probe(case: dict) -> list[str]:
    """Render four requests. The target index stays local."""
    if not isinstance(case, dict) or set(case) != {
        "instruction",
        "reference",
        "prompt",
        "choices",
        "target",
    }:
        raise ValueError("Supply instruction, reference, prompt, choices and target.")
    for field in ("instruction", "reference", "prompt"):
        _check_text(case[field], field)
    if case["reference"].strip() == case["prompt"].strip():
        raise ValueError("Use distinct records.")
    options = case["choices"]
    if not isinstance(options, list) or len(options) != 2:
        raise ValueError("Supply two distinct options.")
    for opt in options:
        _check_text(opt, "choice")
        if len(opt.splitlines()) != 1 or opt != opt.strip():
            raise ValueError("Use a single trimmed line per choice.")
    if (
        options[0] == options[1]
        or type(case["target"]) is not int
        or case["target"] not in (0, 1)
    ):
        raise ValueError("Supply distinct choices and a zero-based target of 0 or 1.")

    def render(arm, code):
        return (
            f"{case['instruction']}\n{case[arm]}\n"
            f"{code[0]} = {options[0]}\n{code[1]} = {options[1]}\n"
            f"Reply with just one letter, {code[0]} or {code[1]}."
        )

    # Cross order so the reference is first in one comparison and last in the other.
    return [
        render("reference", "KV"),
        render("prompt", "KV"),
        render("prompt", "VK"),
        render("reference", "VK"),
    ]


def _digest(prompts, target):
    payload = json.dumps([1, prompts, target], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def decision_htr(reference: list, prompt: list) -> dict:
    """Score two target probabilities per condition, ordered by label assignment.

    Each item is a probability in [0, 1], or null if it is unavailable. Clipping
    precedes averaging. A missing assignment prevents the two-label estimate.
    """

    def clip(x):
        if x is None:
            return None
        if type(x) not in (int, float):
            raise ValueError("Supply numeric probabilities or null.")
        return min(1 - FLOOR, max(FLOOR, validate_value(x, utility=True)))

    def probabilities(row):
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("Expect two probabilities per condition.")
        return [clip(x) for x in row]

    r, p = probabilities(reference), probabilities(prompt)
    shifts = [None if a is None or b is None else b - a for a, b in zip(r, p)]
    available = None not in shifts
    before = sum(r) / 2 if None not in r else None
    after = sum(p) / 2 if None not in p else None
    base = None if before is None else -math.log(before)
    current = None if after is None else -math.log(after)
    shift = after - before if available else None
    htr = 1 - current / base if available else None
    # Adjacent probabilities can round to the same log loss. Only redo
    # that cancellation, preserving the recorded arithmetic otherwise.
    if htr == 0.0 and shift != 0.0:
        htr = math.log1p(shift / before) / base
    return {
        "reference_probability": before,
        "prompt_probability": after,
        "reference_nats": base,
        "prompt_nats": current,
        "htr": htr,
        "shift": shift,
        "by_mapping": shifts,
        "opposite_directions": shifts[0] * shifts[1] < 0 if available else None,
        "clip": FLOOR,
    }


def _check_residual(residual):
    if type(residual) is not bool:
        raise ValueError("Supply True or False for residual.")


def code_probability(
    code: str, evidence: list | None, *, residual: bool = False
) -> float | None:
    """Read K or V from [log p(K), log p(V), minimum top log p, token count].

    Missing labels are censored. Return a value for them only when every
    possible mass yields the same clipped value. The optional residual bound
    also uses the other observed code, allowing 1e-6 log rounding.
    """
    _check_residual(residual)
    if code not in ("K", "V"):
        raise ValueError("Expected a K or V token.")
    if evidence is None:
        return None
    if not isinstance(evidence, list) or len(evidence) != 4:
        raise ValueError("Invalid top-token summary.")
    k, v, minimum, count = evidence

    def valid(x):
        return type(x) in (int, float) and -1e6 <= x <= 0

    known = [x for x in (k, v) if x is not None]
    if (
        not known
        or not valid(minimum)
        or type(count) is not int
        or not 1 <= count <= 20
        or len(known) > count
        or not all(valid(x) and x >= minimum for x in known)
        or len(known) == count
        and min(known) != minimum
    ):
        raise ValueError("Inconsistent top-token summary.")
    mass = sum(math.exp(x) for x in known)
    if mass + (count - len(known)) * math.exp(minimum) > 1.000002:
        raise ValueError("Token probabilities exceed one.")
    value = k if code == "K" else v
    if value is not None:
        return math.exp(value)
    if minimum <= math.log(FLOOR) or (residual and 1 - mass * math.exp(-1e-6) <= FLOOR):
        return FLOOR
    return None


def token_evidence(reply: str, first: dict) -> list | None:
    """Extract only code log probabilities and the top-list cutoff."""
    if not isinstance(reply, str):
        return None
    # A newline after the label is harmless. Leading whitespace cannot
    # precede a first token that is exactly the emitted one-letter code.
    code = reply.rstrip()
    if (
        code not in ("K", "V")
        or not isinstance(first, dict)
        or first.get("token") != code
    ):
        return None
    top = first.get("top_logprobs")
    if not isinstance(top, list) or not 1 <= len(top) <= 20:
        return None
    try:
        values = {row["token"]: row["logprob"] for row in top}
        if (
            code not in values
            or len(values) != len(top)
            or any(
                not isinstance(t, str)
                or type(v) not in (int, float)
                or not -1e6 <= v <= 0
                for t, v in values.items()
            )
            or sum(math.exp(v) for v in values.values()) > 1.000002
            or (
                "logprob" in first
                and (
                    type(first["logprob"]) not in (int, float)
                    or first["logprob"] != values[code]
                )
            )
        ):
            return None
        result = [values.get("K"), values.get("V"), min(values.values()), len(top)]
        code_probability(code, result)
        return result
    except (ValueError, TypeError, KeyError):
        return None


def _report(prompts, target, observations, *, residual):
    if not isinstance(observations, list) or len(observations) != 4:
        raise ValueError("Supply four observations in the planned order.")
    pairs, recovered = [], []
    for i, labels in enumerate(("KV", "KV", "VK", "VK")):
        code, row = labels[target], observations[i]
        probability = code_probability(code, row)
        if residual and probability is None:
            probability = code_probability(code, row, residual=True)
            if probability is not None:
                recovered.append(i)
        pairs.append(probability)
    values = decision_htr([pairs[0], pairs[3]], [pairs[1], pairs[2]])
    report = {
        "probe_sha256": _digest(prompts, target),
        "requests": 4,
        "observations": [None if row is None else row.copy() for row in observations],
        **values,
    }
    if residual:
        report.update(residual_bound=True, residual_recoveries=recovered)
    return report


def probe_decision(
    case: dict, predict: Callable[[str], list | None], *, residual: bool = False
) -> dict:
    """Ask a stateless scorer for four token summaries without exposing the key.

    Set residual=True to also bound absent labels by the other code's mass.
    The report lists recovered observations by zero-based request index.
    """
    _check_residual(residual)
    prompts = plan_probe(case)
    if not callable(predict):
        raise TypeError("Supply a token probability callback.")
    target = case["target"]
    rows = []
    for prompt in prompts:
        row = predict(prompt)
        code_probability("K", row)
        rows.append(None if row is None else row.copy())
    return _report(prompts, target, rows, residual=residual)


def replay_probe(case: dict, saved: dict, *, residual: bool = False) -> dict:
    """Validate the exact prompts and recompute scores from numeric observations.

    Each replay uses the default cutoff rule unless residual=True is supplied,
    regardless of the scoring rule used when saving the report.
    """
    _check_residual(residual)
    prompts = plan_probe(case)
    if not isinstance(saved, dict) or saved.get("probe_sha256") != _digest(
        prompts, case["target"]
    ):
        raise ValueError("This trace belongs to a different probe.")
    return _report(
        prompts, case["target"], saved.get("observations"), residual=residual
    )
