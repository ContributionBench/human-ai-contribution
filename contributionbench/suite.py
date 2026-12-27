"""Choose optional prompt fields on development cases and verify once."""

from __future__ import annotations

import random
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from itertools import combinations, islice

from .cases import _text
from .core import _ID, MAX_CELLS, MAX_EVALS, MAX_FIELDS, validate_schema


def _check_expected(expected):
    if not isinstance(expected, dict) or not expected:
        raise ValueError("expected must map check IDs to single-line answers.")
    validate_schema(["case"], dict.fromkeys(expected, 1))
    for value in expected.values():
        _text(value, "expected answer")
        if value.splitlines() != [value]:
            raise ValueError("Each expected answer must fit on one line.")


def validate_cases(cases: list[dict]) -> None:
    """Validate the two splits before calling an application or grader."""
    if not isinstance(cases, list) or not cases:
        raise ValueError("Provide a nonempty list of dev and verify cases.")
    required = {"id", "split", "input", "expected"}
    allowed = required | {"protected"}
    ids, inputs = set(), {}
    checks = None
    for case in cases:
        if not isinstance(case, dict) or not required <= case.keys() <= allowed:
            raise ValueError(
                "Each case needs id, split, input, expected and optionally protected."
            )
        name, split = case["id"], case["split"]
        if not isinstance(name, str) or not _ID.fullmatch(name):
            raise ValueError(f"Case IDs must match {_ID.pattern}.")
        if name in ids:
            raise ValueError("Case IDs must be unique across both splits.")
        ids.add(name)
        if split not in ("dev", "verify"):
            raise ValueError("Each split must be dev or verify.")
        _text(case["input"], "case input")
        text = case["input"].strip()
        if text in inputs:
            if inputs[text] != split:
                raise ValueError("A case input occurs in both dev and verify.")
            raise ValueError("Duplicate case input. Use repeats for repeated trials.")
        inputs[text] = split
        _check_expected(case["expected"])
        names = list(case["expected"])
        if checks is not None and names != checks:
            raise ValueError("Every case must use the same ordered check IDs.")
        checks = names
        protected = case.get("protected", names)
        if (
            not isinstance(protected, list)
            or any(
                not isinstance(key, str) or key not in case["expected"]
                for key in protected
            )
            or len(set(protected)) != len(protected)
        ):
            raise ValueError("protected must list distinct IDs from expected.")
    if set(inputs.values()) != {"dev", "verify"}:
        raise ValueError("Both dev and verify need at least one case.")


def grade(answer: str, expected: dict) -> dict[str, int]:
    """Match trimmed lines in order. A line count mismatch fails every check."""
    _check_expected(expected)
    if not isinstance(answer, str):
        raise TypeError("Expected a string answer.")
    lines = answer.strip().splitlines()
    if len(lines) != len(expected):
        return dict.fromkeys(expected, 0)
    return {
        key: int(line.strip() == value.strip())
        for (key, value), line in zip(expected.items(), lines, strict=True)
    }


def plan_masks(n: int, *, max_masks: int = 32) -> list[str]:
    """Keep the full control and every single omission in a bounded plan."""
    if type(n) is not int or not 1 <= n <= MAX_FIELDS:
        raise ValueError(f"Expected 1 to {MAX_FIELDS} optional fields.")
    if type(max_masks) is not int or not n + 1 <= max_masks <= MAX_EVALS:
        raise ValueError(
            f"max_masks must be {n + 1} to {MAX_EVALS} to include every single cut."
        )
    full = "1" * n
    masks = [full] + [full[:i] + "0" + full[i + 1 :] for i in range(n)]
    if n > 1 and len(masks) < max_masks:
        masks.append("0" * n)
    for size in range(2, n):
        for cut in combinations(range(n), size):
            if len(masks) >= max_masks:
                return masks
            bits = list(full)
            for index in cut:
                bits[index] = "0"
            masks.append("".join(bits))
    return masks


def _copy_case(case):
    return {
        **case,
        "expected": case["expected"].copy(),
        "protected": list(case.get("protected", case["expected"])),
    }


def _measure(cases, masks, repeats, workers, evaluate):
    rows = {mask: {case["id"]: [] for case in cases} for mask in masks}

    def measure(job):
        case, mask, repeat = job
        try:
            result = evaluate(_copy_case(case), mask, repeat)
        except StopIteration:
            # A depleted replay iterator must not silently truncate map().
            raise ValueError("Evaluator ran out of observations.") from None
        if not isinstance(result, dict) or result.keys() != case["expected"].keys():
            raise ValueError("Evaluator must return exactly the expected check IDs.")
        values = tuple(result[key] for key in case["expected"])
        if any(type(v) not in (bool, int, float) or v not in (0, 1) for v in values):
            raise ValueError("Each check must return 0 or 1.")
        return case["id"], mask, tuple(map(int, values))

    jobs = (
        (case, mask, repeat)
        for case in cases
        for repeat in range(1, repeats + 1)
        for mask in masks
    )
    if workers == 1:
        for name, mask, scores in map(measure, jobs):
            rows[mask][name].append(scores)
    else:
        # Bound queued work on Python versions where map submits eagerly.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while batch := list(islice(jobs, 2 * workers)):
                for name, mask, scores in pool.map(measure, batch):
                    rows[mask][name].append(scores)
    return rows


def _interval(changes, total):
    """Paired percentile bootstrap of whole cases, conditional on observed runs."""
    if len(changes) < 2:
        return None
    if min(changes) == max(changes):
        return [sum(changes) / total] * 2
    rng = random.Random(42)
    changes = sorted(changes)
    draws = sorted(sum(rng.choices(changes, k=len(changes))) for _ in range(2000))
    return [draws[49] / total, draws[1949] / total]


def _compare(cases, rows, fields, mask, cost, tolerance, floor, *, detail=False):
    baseline = rows["1" * len(fields)]
    dropped = [key for key, bit in zip(fields, mask, strict=True) if bit == "0"]
    regressions, failures, unstable, changes, records = [], [], [], [], []
    before_total = total = persistent_protected = 0
    passed_checks = set()
    for case in cases:
        name, checks = case["id"], case["expected"]
        before, after = baseline[name], rows[mask][name]
        count = len(checks) * len(before)
        original, current = sum(map(sum, before)), sum(map(sum, after))
        before_total += original
        total += count
        changes.append(current - original)
        if current < original:
            regressions.append(name)
        varies = len(set(before)) > 1 or len(set(after)) > 1
        if varies:
            unstable.append(name)
        lost, gained = [], []
        protected = set(case["protected"])
        for i, (old, new) in enumerate(zip(before, after, strict=True), 1):
            for key, a, b in zip(checks, old, new, strict=True):
                if detail and b:
                    passed_checks.add(key)
                if a == b:
                    if detail and not b and key in protected:
                        persistent_protected += 1
                    continue
                event = {"check": key, "repeat": i}
                if a and key in protected:
                    failures.append({"case": name, **event})
                if detail:
                    (lost if a else gained).append(event)
        if detail:
            records.append(
                {
                    "id": name,
                    "full_score": original / count,
                    "score": current / count,
                    "delta": (current - original) / count,
                    "unstable": varies,
                    "protected": case["protected"],
                    "lost": lost,
                    "gained": gained,
                }
            )

    delta = sum(changes)
    passed = before_total + delta
    meets_floor = passed > 0 and passed >= floor * total
    result = {
        "mask": mask,
        "drop": dropped,
        "cost": cost,
        "score": passed / total,
        "delta": delta / total,
        "eligible": meets_floor and not failures and delta >= -tolerance * total,
        "regressed": regressions,
        "protected_failures": failures,
        "unstable": unstable,
    }
    if detail:
        result.update(
            full_score=before_total / total,
            passed=passed,
            full_passed=before_total,
            total=total,
            persistent_protected=persistent_protected,
            zero_checks=[k for k in cases[0]["expected"] if k not in passed_checks],
            meets_floor=meets_floor,
            case_count=len(cases),
            ci95=_interval(changes, total),
            cases=records,
        )
    return result


def optimize(
    fields: list[str] | tuple[str, ...],
    cases: list[dict],
    evaluate: Callable[[dict, str, int], dict],
    *,
    repeats: int = 1,
    max_masks: int = 32,
    max_drop: float = 0.0,
    min_score: float = 0.0,
    workers: int = 1,
    costs: dict[str, int] | None = None,
    on_freeze: Callable[[str], None] | None = None,
) -> dict:
    """Minimize cost on dev and verify once. Require a positive score on each split."""
    if isinstance(fields, tuple):
        fields = list(fields)
    validate_schema(fields, {"score": 1})
    validate_cases(cases)
    if not callable(evaluate) or (on_freeze is not None and not callable(on_freeze)):
        raise ValueError("evaluate and any on_freeze hook must be callable.")
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer.")
    if type(workers) is not int or not 1 <= workers <= 32:
        raise ValueError("workers must be an integer from 1 to 32.")
    if type(max_drop) not in (int, float) or not 0 <= max_drop <= 1:
        raise ValueError("max_drop must be a fraction in [0, 1].")
    if type(min_score) not in (int, float) or not 0 <= min_score <= 1:
        raise ValueError("min_score must be a fraction in [0, 1].")
    tolerance = Fraction(str(max_drop))
    floor = Fraction(str(min_score))
    fields = fields.copy()
    masks = plan_masks(len(fields), max_masks=max_masks)
    full = masks[0]
    if costs is None:
        costs = {mask: mask.count("1") for mask in masks}
    if (
        not isinstance(costs, dict)
        or costs.keys() != set(masks)
        or any(type(v) is not int or not 0 <= v < 2**63 for v in costs.values())
    ):
        raise ValueError(
            "Provide a nonnegative integer cost below 2**63 for each planned mask."
        )
    costs = costs.copy()
    dev = [_copy_case(c) for c in cases if c["split"] == "dev"]
    verify = [_copy_case(c) for c in cases if c["split"] == "verify"]
    budget = repeats * (len(dev) * len(masks) + 2 * len(verify))
    if budget > MAX_EVALS or budget * len(dev[0]["expected"]) > MAX_CELLS:
        raise ValueError(
            f"Suite exceeds {MAX_EVALS} calls or {MAX_CELLS} check values."
        )

    rows = _measure(dev, masks, repeats, workers, evaluate)
    candidates = [
        _compare(dev, rows, fields, m, costs[m], tolerance, floor) for m in masks
    ]
    passing = [c for c in candidates if c["eligible"]]
    singles = {c["drop"][0] for c in passing if len(c["drop"]) == 1}
    interactions = [
        c
        for c in candidates
        if not c["eligible"] and len(c["drop"]) > 1 and singles.issuperset(c["drop"])
    ]
    # With no passing mask, measure only the original on verification for
    # diagnostics. Its development failure still forces a rejected result.
    chosen = min(
        passing,
        key=lambda c: (c["cost"], -c["score"], len(c["drop"]), c["mask"]),
        default=candidates[0],
    )
    mask = chosen["mask"]
    development = _compare(
        dev, rows, fields, mask, costs[mask], tolerance, floor, detail=True
    )

    if on_freeze is not None:
        on_freeze(mask)
    frozen = [full] if mask == full else [full, mask]
    validation = _measure(verify, frozen, repeats, workers, evaluate)
    verification = _compare(
        verify, validation, fields, mask, costs[mask], tolerance, floor, detail=True
    )
    status = "rejected"
    if development["eligible"] and verification["eligible"]:
        status = "unchanged" if mask == full else "verified"
    return {
        "status": status,
        "fields": fields,
        "mask": mask,
        "keep": [key for key, flag in zip(fields, mask, strict=True) if flag == "1"],
        "drop": chosen["drop"],
        "full_cost": costs[full],
        "selected_cost": costs[mask],
        "repeats": repeats,
        "max_drop": max_drop,
        "min_score": min_score,
        "tested": len(masks),
        "complete": len(masks) == 2 ** len(fields),
        "evaluations": repeats * (len(dev) * len(masks) + len(verify) * len(frozen)),
        "dev": development,
        "verify": verification,
        "candidates": candidates,
        "interactions": interactions,
    }
