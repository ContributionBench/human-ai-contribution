"""Budgeted field interventions and signed attributions for ordered output units."""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from collections.abc import Callable, Sequence
from decimal import Context, Decimal, localcontext

MAX_FIELDS = 128
MAX_UNITS = 4096
MAX_EVALS = 65_536
MAX_STEPS = 1_000_000
MAX_CELLS = 1_048_576
MAX_WORK = 16_777_216

_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")
_EPSILON = Decimal("1e-8")
_MIN_COVERAGE = Decimal("0.99")


def _number(value, label, utility=False):
    if type(value) is bool and utility:
        return float(value)
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be numeric")
    try:
        converted = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} is outside the float range") from exc
    if type(value) is int and converted != value:
        raise ValueError(f"{label} integer would lose precision as a float")
    value = converted
    if not math.isfinite(value) or value < 0 or (utility and value > 1):
        limits = "in [0, 1]" if utility else "nonnegative"
        raise ValueError(f"{label} must be finite and {limits}")
    return value


def _decimal(value):
    # A float's shortest round-tripping string can differ from its exact
    # integer value above 2**53, even for a lossless integer conversion.
    return Decimal(int(value)) if value >= 2**53 else Decimal(str(value))


def validate_value(value, *, utility: bool) -> float:
    """Validate one numeric observation, admitting booleans for utility."""
    return _number(value, "utility" if utility else "loss", utility)


def validate_schema(fields: list[str], units: dict[str, float]) -> None:
    """Check identifiers and weights independently of any evaluator."""
    if not isinstance(fields, list) or not 1 <= len(fields) <= MAX_FIELDS:
        raise ValueError(f"expected a list of 1 to {MAX_FIELDS} fields")
    if not isinstance(units, dict) or not 1 <= len(units) <= MAX_UNITS:
        raise ValueError(f"expected a mapping of 1 to {MAX_UNITS} units")
    for name in (*fields, *units):
        if not isinstance(name, str) or not _ID.fullmatch(name):
            raise ValueError(f"field and unit IDs must match {_ID.pattern}")
    if len(set(fields)) != len(fields):
        raise ValueError("field IDs must be unique")
    weights = [_number(w, "unit weight") for w in units.values()]
    if not any(weights):
        raise ValueError("at least one unit weight must be positive")


def _design(n, method, samples, seed, max_evals, unit_count):
    """Return ordered masks and multiplicities of sampled predecessor sets."""
    if type(n) is not int or not 1 <= n <= MAX_FIELDS:
        raise ValueError(f"field count must be an integer from 1 to {MAX_FIELDS}")
    if type(unit_count) is not int or not 1 <= unit_count <= MAX_UNITS:
        raise ValueError(f"unit count must be an integer from 1 to {MAX_UNITS}")
    if method not in ("loo", "exact", "sample"):
        raise ValueError("method must be 'loo', 'exact' or 'sample'")
    if type(max_evals) is not int or not 2 <= max_evals <= MAX_EVALS:
        raise ValueError(f"max_evals must be an integer from 2 to {MAX_EVALS}")
    if type(seed) is not int or not -(2**63) <= seed < 2**63:
        raise ValueError("seed must be a signed 64-bit integer")
    if type(samples) is not int or samples < 1:
        raise ValueError("samples must be a positive integer")

    # The leftmost character corresponds to the first field.
    full = (1 << n) - 1
    seen = {0: None, full: None}
    counts = []
    if method == "exact":
        if full + 1 > max_evals:
            raise ValueError(f"exact needs {full + 1} masks, exceeding max_evals")
        seen.update(dict.fromkeys(range(1, full)))
    elif method == "loo":
        for i in range(n):
            seen[full ^ (1 << (n - i - 1))] = None
        if len(seen) > max_evals:
            raise ValueError(f"loo needs {len(seen)} masks, exceeding max_evals")
    else:
        if n * samples > MAX_STEPS:
            raise ValueError(f"samples times field count exceeds {MAX_STEPS}")
        # Random uses abs(seed) for integer seeds. Use all 64 bits instead.
        rng = random.Random(seed % (1 << 64))
        counts = [Counter() for _ in range(n)]
        for _ in range(samples):
            order = list(range(n))
            rng.shuffle(order)
            before = 0
            for i in order:
                counts[i][before] += 1
                before |= 1 << (n - i - 1)
                seen[before] = None
                if len(seen) > max_evals:
                    raise ValueError("sample plan exceeds max_evals")
    if len(seen) * unit_count > MAX_CELLS:
        raise ValueError(f"mask count times unit count exceeds {MAX_CELLS}")
    edges = {"loo": n, "exact": n * len(seen) // 2, "sample": n * samples}
    if edges[method] * unit_count > MAX_WORK:
        raise ValueError(f"requested more than {MAX_WORK} unit comparisons")
    return [format(mask, f"0{n}b") for mask in seen], counts


def plan(
    n: int,
    *,
    method: str = "loo",
    samples: int = 128,
    seed: int = 42,
    max_evals: int = 512,
    unit_count: int = 1,
) -> list[str]:
    """List each mask once, starting with the reference and full intervention."""
    masks, _ = _design(n, method, samples, seed, max_evals, unit_count)
    return masks


def _edges(n, i, method, counts, rows):
    """Yield each predecessor, successor and integer path multiplicity."""
    bit = 1 << (n - i - 1)
    full = (1 << n) - 1
    if method == "loo":
        yield rows[full ^ bit], rows[full], 1
    elif method == "sample":
        for before, count in counts[i].items():
            yield rows[before], rows[before | bit], count
    else:
        # Exactly k! (n-k-1)! permutations put this set before field i.
        paths = [math.factorial(k) * math.factorial(n - k - 1) for k in range(n)]
        for before in rows:
            if not before & bit:
                yield rows[before], rows[before | bit], paths[before.bit_count()]


def _float_or_none(number):
    if number is None:
        return None
    value = float(number)
    if not math.isfinite(value):
        return None
    return value if value else 0.0


def _components(delta, baseline, weights, loss):
    """Normalize signed changes with one fixed baseline and support."""
    if loss:
        gains = [d / b if b > _EPSILON else None for d, b in zip(delta, baseline)]
        denominator = sum(baseline)
    else:
        gains = delta
        denominator = len(gains)
    pooled = sum(delta) / denominator if denominator else None
    kept = [(w, g) for w, g in zip(weights, gains) if w and g is not None]
    retained = sum((w for w, _ in kept), Decimal(0))
    coverage = retained / sum(weights)
    weighted = None
    if coverage >= _MIN_COVERAGE:
        weighted = sum(w * g for w, g in kept) / retained
    return gains, weighted, pooled, coverage


def _summarize(delta, baseline, weights, loss):
    gains, weighted, pooled, coverage = _components(delta, baseline, weights, loss)
    return {
        "gains": list(map(_float_or_none, gains)),
        "weighted": _float_or_none(weighted),
        "pooled": _float_or_none(pooled),
        "coverage": float(coverage),
    }


def _permutation_se(n, i, counts, scores, samples, estimate):
    """Standard errors over iid random orders, conditional on the fixed mask table."""
    bit = 1 << (n - i - 1)
    errors = {}
    for col, label in enumerate(("weighted", "pooled")):
        if samples < 2 or estimate[label] is None:
            errors[label] = None
            continue
        # Welford's recurrence with predecessor multiplicities. Aggregate the
        # output units *before* taking variance so their covariance is retained.
        k = 0
        mean = ss = Decimal(0)
        for before, count in counts[i].items():
            x = scores[before | bit][col] - scores[before][col]
            diff = x - mean
            ss += diff * diff * k * count / (k + count)
            k += count
            mean += diff * count / k
        errors[label] = _float_or_none((ss / (k * (k - 1))).sqrt())
    return errors


def analyze(
    fields: list[str],
    units: dict[str, float],
    evaluate: Callable[[str], Sequence[float]],
    *,
    mode: str = "loss",
    method: str = "loo",
    samples: int = 128,
    seed: int = 42,
    max_evals: int = 512,
) -> dict:
    """Evaluate each planned mask once. See docs/methods.md for interpretation."""
    validate_schema(fields, units)
    if mode not in ("loss", "utility"):
        raise ValueError("mode must be 'loss' or 'utility'")
    if not callable(evaluate):
        raise TypeError("evaluate must be callable")
    n, m = len(fields), len(units)
    masks, counts = _design(n, method, samples, seed, max_evals, m)

    # Snapshot the schema and each response, even if the caller reuses a buffer.
    names, ids = list(fields), list(units)
    weights = [_decimal(float(w)) for w in units.values()]
    loss = mode == "loss"
    rows = {}
    for mask in masks:
        values = evaluate(mask)
        if (
            not isinstance(values, Sequence)
            or isinstance(values, (str, bytes, bytearray))
            or len(values) != m
        ):
            raise ValueError(f"expected {m} unit values for mask {mask}")
        rows[int(mask, 2)] = tuple(
            _decimal(_number(v, f"{mode} for mask {mask}", not loss))
            for v in values
        )

    baseline, full = rows[0], rows[(1 << n) - 1]
    result = {
        "mode": mode,
        "method": method,
        "fields": names,
        "units": ids,
        "weights": list(map(float, weights)),
        "evaluations": len(rows),
        "baseline": list(map(float, baseline)),
        "full": list(map(float, full)),
        "attributions": [],
    }
    if method == "sample":
        result.update(samples=samples, seed=seed)
        # A complete sampled plan already paid for every coalition. Recover
        # exact Shapley values from it while keeping the callback order intact.
        if len(rows) == 1 << n:
            method = "exact"
            result.update(method=method, requested_method="sample")

    # Decimal intermediates avoid overflow in sums and products of finite floats.
    # Normalization is linear because the baseline and the retained set are fixed.
    sign = -1 if loss else 1
    # 660 digits cover the span of finite float inputs plus the path count
    # (at most 16!) when large signed changes cancel before normalization.
    with localcontext(Context(prec=660)):
        change = [sign * (y - x) for x, y in zip(baseline, full)]
        result.update(_summarize(change, baseline, weights, loss))
        if method == "sample":
            scores = {}
            for mask, row in rows.items():
                diff = [sign * (y - x) for x, y in zip(baseline, row)]
                scores[mask] = _components(diff, baseline, weights, loss)[1:3]
        for i, field in enumerate(names):
            totals = [Decimal(0)] * m
            paths = 0
            for before, after, count in _edges(n, i, method, counts, rows):
                paths += count
                for j in range(m):
                    totals[j] += count * (after[j] - before[j])
            delta = [sign * t / paths for t in totals]
            score = _summarize(delta, baseline, weights, loss)
            row = {
                "field": field,
                "weighted": score["weighted"],
                "pooled": score["pooled"],
                "units": score["gains"],
            }
            if method == "sample":
                row["permutation_se"] = _permutation_se(
                    n, i, counts, scores, samples, score
                )
            result["attributions"].append(row)
    return result
