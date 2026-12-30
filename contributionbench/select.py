"""Find the least costly tested prompt meeting a task score requirement."""

from __future__ import annotations

from decimal import Context, Decimal, localcontext

from .cases import Case, Observations
from .core import _decimal, validate_value


def select_prompt(case: Case, rows, *, min_score=None, cost="chars") -> dict:
    """Choose among measured outcomes. Defaults to matching the best observed score.

    'chars' counts Unicode code points, including inserted newlines. 'fields'
    counts included fields. The instruction is common to every candidate.
    """
    if cost not in ("chars", "fields"):
        raise ValueError("Cost must be 'chars' or 'fields'.")
    obs = Observations(case, rows)
    if obs.mode != "utility":
        raise ValueError(
            "Selection requires real task scores or answers, not fixed-answer losses."
        )
    n = len(case.fields)
    full = "1" * n
    if full not in obs.rows:
        raise ValueError(f"Missing full prompt {full} for comparison.")
    if obs.truncated.get(full):
        raise ValueError("Full prompt was truncated. Raise the token cap and rerun.")
    sizes = [len(text) + 1 if cost == "chars" else 1 for text in case.fields.values()]

    def size(mask):
        return sum(length for flag, length in zip(mask, sizes) if flag == "1")

    # Compare decimal numerators before dividing. In binary arithmetic a score
    # exactly on the requested boundary can otherwise lose a tie or fail it.
    with localcontext(Context(prec=1100)):
        weights = [_decimal(float(x)) for x in case.weights.values()]
        total = sum(weights)
        scores = {
            mask: sum(Decimal(str(v)) * w for v, w in zip(values, weights, strict=True))
            for mask, values in obs.rows.items()
            if not obs.truncated.get(mask)
        }
        best = max(scores.values())
        threshold = (
            best
            if min_score is None
            else Decimal(str(validate_value(min_score, utility=True))) * total
        )
        if threshold > best:
            raise ValueError(
                f"No measured prompt meets the threshold. Best observed score: {best / total:.6g}."
            )
        winner = min(
            (size(mask), -v, mask) for mask, v in scores.items() if v >= threshold
        )[2]
        return {
            "mask": winner,
            "keep": [name for name, flag in zip(case.fields, winner) if flag == "1"],
            "drop": [name for name, flag in zip(case.fields, winner) if flag == "0"],
            "score": float(scores[winner] / total),
            "best_score": float(best / total),
            "min_score": float(threshold / total),
            "full_score": float(scores[full] / total),
            "cost": cost,
            "selected_cost": size(winner),
            "full_cost": sum(sizes),
            "tested": len(scores),
            "complete": len(scores) == 2**n,
        }
