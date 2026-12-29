"""Partition a fixed-answer H_TR by evidence transitions in two saved reviews."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from decimal import Context, Decimal, localcontext

from .core import _components, _float_or_none, validate_schema, validate_value
from .ideas import _CODES, _merge, plan_ideas, trace_ideas
from .pair import MAX_CHARS, MAX_PASSAGES, _check_text, _measure, _passages

_PARTS = (
    "new_support",
    "already_supported",
    "reversal",
    "contradicted",
    "untraced",
    "unresolved",
)
_STATUSES = tuple(_CODES[0].values())


def _units(units):
    if not isinstance(units, list) or not 1 <= len(units) <= MAX_PASSAGES:
        raise ValueError(f"Supply a list of 1 to {MAX_PASSAGES} claims.")
    weights, texts, before, after = {}, [], [], []
    for row in units:
        fields = {"id", "weight", "text", "reference_nats", "prompt_nats"}
        if not isinstance(row, dict) or set(row) != fields:
            raise ValueError(
                "Expected id, weight, text, reference_nats and prompt_nats."
            )
        name, text = row["id"], row["text"]
        if not isinstance(name, str) or name in weights:
            raise ValueError("Each claim needs a unique string ID.")
        _check_text(text, "claim")
        weights[name] = row["weight"]
        texts.append(text)
        before.append(
            Decimal(str(validate_value(row["reference_nats"], utility=False)))
        )
        after.append(Decimal(str(validate_value(row["prompt_nats"], utility=False))))
    validate_schema(["prompt"], weights)
    if sum(map(len, texts)) > MAX_CHARS:
        raise ValueError(f"Claims exceed {MAX_CHARS:,} Unicode code points.")
    return (
        list(weights),
        [Decimal(str(float(w))) for w in weights.values()],
        texts,
        before,
        after,
    )


def _citations(row, size):
    status, refs = row["status"], row["sources"]
    if (
        status not in _STATUSES
        or not isinstance(refs, list)
        or any(type(i) is not int or not 1 <= i <= size for i in refs)
        or refs != sorted(set(refs))
        or bool(refs) != (status in ("supported", "contradicted"))
    ):
        raise ValueError("Invalid review status or source IDs.")


def _matches_passages(text, parts):
    # Preserve old source IDs and exact unit boundaries on v0.4.0/1 replay.
    return _passages(text) == parts or _passages(text, legacy=True) == parts


def _validate_review(report, texts):
    """Check structure, local citation ranges and the original agreement rule."""
    required = {"sources", "claims", "counts", "requests"}
    metadata = {"model", "reviewer_model", "reviewer_provider", "usage"}
    if (
        not isinstance(report, dict)
        or not required <= report.keys() <= required | metadata
    ):
        raise ValueError("Supply the full report returned by trace_ideas.")
    sources, claims = report["sources"], report["claims"]
    if not isinstance(sources, list) or not 1 <= len(sources) <= MAX_PASSAGES:
        raise ValueError("Invalid source passage list.")
    passages = []
    for i, row in enumerate(sources, 1):
        if (
            not isinstance(row, dict)
            or set(row) != {"id", "text"}
            or type(row["id"]) is not int
            or row["id"] != i
        ):
            raise ValueError("Source IDs must be consecutive and start at 1.")
        _check_text(row["text"], "source")
        passages.append(row["text"])
    source = "".join(passages)
    _check_text(source, "prompt")
    if not _matches_passages(source, passages):
        raise ValueError("Source passages do not match trace_ideas boundaries.")
    n = len(texts)
    if not isinstance(claims, list) or len(claims) != n:
        raise ValueError("Review must cover every supplied claim exactly once.")
    requests = report["requests"]
    if type(requests) is not int or not any(
        requests == 2 * ((n + batch - 1) // batch) for batch in range(1, n + 1)
    ):
        raise ValueError("Inconsistent number of review requests.")
    counts = dict.fromkeys(_STATUSES, 0)
    for i, (claim, text) in enumerate(zip(claims, texts, strict=True), 1):
        if (
            not isinstance(claim, dict)
            or set(claim) != {"id", "text", "status", "sources", "reason", "reviews"}
            or type(claim["id"]) is not int
            or claim["id"] != i
            or claim["text"] != text
        ):
            raise ValueError(
                "Review claim IDs and exact texts must match the supplied order."
            )
        _citations(claim, len(sources))
        votes = claim["reviews"]
        if not isinstance(votes, list) or len(votes) != 2:
            raise ValueError("Every claim requires two parsed review slots.")
        for vote in votes:
            if vote is None:
                continue
            if not isinstance(vote, dict) or set(vote) != {"status", "sources"}:
                raise ValueError("Malformed review vote.")
            _citations(vote, len(sources))
        if _merge(*votes) != (claim["status"], claim["sources"], claim["reason"]):
            raise ValueError("Claim resolution does not match the two saved votes.")
        counts[claim["status"]] += 1
    if report["counts"] != counts or any(
        type(v) is not int for v in report["counts"].values()
    ):
        raise ValueError("Review totals do not match the claim statuses.")
    return claims


def _transition(before, after):
    if "unresolved" in (before, after):
        return "unresolved"
    if after != "supported":
        return after
    return {
        "untraced": "new_support",
        "supported": "already_supported",
        "contradicted": "reversal",
    }[before]


def evidence_htr(
    units: list[dict], reference_review: dict, prompt_review: dict
) -> dict:
    """Split signed H_TR by claim status changes without dropping uncertain reviews.

    Supply one reference_nats and prompt_nats per exact claim, plus the two
    trace_ideas reports on that ordered list. No model is called. The reports
    do not authenticate the losses or prove that the citations are correct.
    """
    ids, weights, texts, base, full = _units(units)
    left = _validate_review(reference_review, texts)
    right = _validate_review(prompt_review, texts)
    counts = dict.fromkeys(_PARTS, 0)
    masses = dict.fromkeys(_PARTS, Decimal(0))
    kept = masses.copy()
    numerators = masses.copy()
    rows = []
    with localcontext(Context(prec=660)):
        delta = [a - b for a, b in zip(base, full)]
        gains, weighted, pooled, coverage = _components(delta, base, weights, True)
        total = sum(weights)
        retained = sum(w for w, g in zip(weights, gains) if g is not None)
        score = _float_or_none(weighted)
        for i, (name, w, g, a, b) in enumerate(
            zip(ids, weights, gains, left, right), 1
        ):
            part = _transition(a["status"], b["status"])
            counts[part] += 1
            masses[part] += w
            contribution = None
            if g is not None:
                kept[part] += w
                numerators[part] += w * g
                if score is not None:
                    contribution = _float_or_none(w * g / retained)
            rows.append(
                {
                    "id": name,
                    "claim_id": i,
                    "weight": float(w),
                    "reference_status": a["status"],
                    "prompt_status": b["status"],
                    "reference_sources": a["sources"].copy(),
                    "prompt_sources": b["sources"].copy(),
                    "part": part,
                    "gain": _float_or_none(g),
                    "contribution": contribution,
                }
            )
        return {
            "weighted": score,
            "pooled": _float_or_none(pooled),
            "coverage": float(coverage),
            "parts": {
                k: _float_or_none(v / retained) if score is not None else None
                for k, v in numerators.items()
            },
            "masses": {k: float(v / total) for k, v in masses.items()},
            "retained_masses": {k: float(v / total) for k, v in kept.items()},
            "counts": counts,
            "units": rows,
        }


def _score_claims(reference, prompt, texts, scorer, weights):
    if not callable(scorer):
        raise TypeError("Supply a callable fixed-answer scorer.")
    if weights is None:
        weights = [1] * len(texts)
    if (
        not isinstance(weights, Sequence)
        or isinstance(weights, (str, bytes, bytearray))
        or len(weights) != len(texts)
    ):
        raise ValueError("Supply one weight per claim in answer order.")
    priorities = {f"claim_{i}": w for i, w in enumerate(weights, 1)}
    validate_schema(["prompt"], priorities)
    # These boundaries also identify the reviewed claims. Merging across a
    # missing token would change both the evidence and the priority assignment.
    before, counts = _measure(scorer, reference, texts)
    after, other_counts = _measure(scorer, prompt, texts)
    if counts != other_counts:
        raise ValueError("Output token counts changed between conditions.")
    return [
        {
            "id": name,
            "weight": weight,
            "text": text,
            "reference_nats": b,
            "prompt_nats": c,
        }
        for (name, weight), text, b, c in zip(
            priorities.items(), texts, before, after, strict=True
        )
    ]


def _with_reviews(units, left, right):
    return {
        **evidence_htr(units, left, right),
        "reference_review": left,
        "prompt_review": right,
    }


def review_htr(
    reference: str,
    prompt: str,
    answer: str,
    scorer,
    predict,
    *,
    reviewer=None,
    weights=None,
    batch_size: int = 8,
) -> dict:
    """Score one continuous answer before reviewing it against each prompt.

    Supply a teacher-forced scorer and a text reviewer as in trace_ideas.
    Both review plans and both sets of losses are checked before the first
    reviewer request. The returned reports include private prompts and claims.
    """
    if not callable(predict) or (reviewer is not None and not callable(reviewer)):
        raise TypeError("Supply callable text predictors for both reviews.")
    _check_text(answer, "answer")
    texts = _passages(answer)
    plan_ideas(reference, texts, batch_size=batch_size)
    plan_ideas(prompt, texts, batch_size=batch_size)
    units = _score_claims(reference, prompt, texts, scorer, weights)
    left = trace_ideas(
        reference, texts, predict, reviewer=reviewer, batch_size=batch_size
    )
    right = trace_ideas(
        prompt, texts, predict, reviewer=reviewer, batch_size=batch_size
    )
    return _with_reviews(units, left, right)


def rescore_htr(
    reference_review: dict,
    prompt_review: dict,
    scorer,
    *,
    weights=None,
) -> dict:
    """Reuse two complete CLI claim reviews and rescore locally without reviewer calls.

    Reconstruct both prompts and the original continuous answer from their
    numbered passages. Both reports must use the automatic answer boundaries.
    """
    claims = (
        reference_review.get("claims") if isinstance(reference_review, dict) else None
    )
    if not isinstance(claims, list) or not 1 <= len(claims) <= MAX_PASSAGES:
        raise ValueError("Supply a complete reference review.")
    texts = []
    for row in claims:
        text = row.get("text") if isinstance(row, dict) else None
        _check_text(text, "claim")
        texts.append(text)
    answer = "".join(texts)
    _check_text(answer, "answer")
    if not _matches_passages(answer, texts):
        raise ValueError(
            "Expected automatic answer boundaries. Use evidence_htr for custom claims."
        )
    prompts = []
    for report in (reference_review, prompt_review):
        _validate_review(report, texts)
        prompts.append("".join(row["text"] for row in report["sources"]))
    left, right = deepcopy(reference_review), deepcopy(prompt_review)
    units = _score_claims(*prompts, texts, scorer, weights)
    return _with_reviews(units, left, right)
