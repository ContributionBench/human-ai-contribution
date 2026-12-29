"""Check which requested propositions a finished draft expresses."""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction

from .core import validate_schema
from .ideas import plan_ideas, trace_ideas
from .pair import MAX_PASSAGES, _check_text

_STATUS = {
    "supported": "kept",
    "contradicted": "reversed",
    "untraced": "untraced",
    "unresolved": "uncertain",
}


def _prepare(ideas):
    """Copy the checklist before calling either model. Keep priorities private."""
    if not isinstance(ideas, list) or not 1 <= len(ideas) <= MAX_PASSAGES:
        raise ValueError(f"Supply a list of 1 to {MAX_PASSAGES} requested ideas.")
    weights, texts = {}, []
    for item in ideas:
        if not isinstance(item, dict) or set(item) not in (
            {"id", "text"},
            {"id", "text", "weight"},
        ):
            raise ValueError("Each idea needs an id, text and optionally a weight.")
        name, text = item["id"], item["text"]
        if not isinstance(name, str) or name in weights:
            raise ValueError("Each idea needs a unique string ID.")
        _check_text(text, "idea")
        texts.append(text)
        weights[name] = item.get("weight", 1)
    validate_schema(["draft"], weights)
    if any(weight <= 0 for weight in weights.values()):
        raise ValueError("Every requested idea must have positive weight.")
    if len({text.strip() for text in texts}) != len(texts):
        raise ValueError("Each requested idea must have distinct text.")
    return weights, texts


def plan_uptake(ideas: list[dict], draft: str, *, batch_size: int = 8) -> list[str]:
    """Return exact request texts with the draft as evidence for the checklist."""
    _, texts = _prepare(ideas)
    return plan_ideas(draft, texts, batch_size=batch_size)


def trace_uptake(
    ideas: list[dict],
    draft: str,
    predict: Callable[[str], str],
    *,
    reviewer: Callable[[str], str] | None = None,
    batch_size: int = 8,
) -> dict:
    """Compare requested propositions with the draft, using two fresh reviews.

    All four categories retain their weight. Sensitivity bounds vary only how
    uncertain items resolve. This describes the checklist and supplied draft.
    supported_share is None if no idea received two valid review rows.
    Both input texts are included in the requests and returned report.
    """
    weights, texts = _prepare(ideas)
    audit = trace_ideas(draft, texts, predict, reviewer=reviewer, batch_size=batch_size)
    # Sum the supplied decimals before converting to ratios. In particular,
    # two valid large weights can overflow if they are added as floats.
    mass = dict.fromkeys(_STATUS.values(), Fraction(0))
    rows = []
    for (name, weight), claim in zip(weights.items(), audit["claims"], strict=True):
        status = _STATUS[claim["status"]]
        mass[status] += Fraction(str(weight))
        rows.append(
            {
                "id": name,
                "text": claim["text"],
                "weight": weight,
                "status": status,
                "passages": claim["sources"],
                "reason": claim["reason"],
                "reviews": claim["reviews"],
            }
        )
    total = sum(mass.values())
    shares = {status: float(value / total) for status, value in mass.items()}
    upper = float((mass["kept"] + mass["uncertain"]) / total)
    # A disagreement or abstention still supplies two well-formed votes.
    invalid = sum(row["reason"] == "invalid_review" for row in rows)
    valid = len(rows) - invalid
    status = "complete" if not invalid else "partial" if valid else "no_valid_pairs"
    return {
        "passages": audit["sources"],
        "ideas": rows,
        "review_status": status,
        "valid_pairs": valid,
        "invalid_pairs": invalid,
        "counts": {label: audit["counts"][key] for key, label in _STATUS.items()},
        "weighted_shares": shares,
        "supported_share": shares["kept"] if valid else None,
        "sensitivity": [shares["kept"], upper],
        "requests": audit["requests"],
    }
