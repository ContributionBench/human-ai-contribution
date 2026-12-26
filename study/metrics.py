"""Fixed-answer scores and controls for three ordered decisions and one receipt.

No model execution or response data are needed. See METRICS.md for units, coverage,
prescribed downstream weights and the interpretation of the probability controls.
"""

from math import exp, expm1, fsum, isfinite

EPSILON = 1e-8
MIN_COVERAGE = 0.99
KINDS = ("core", "core", "core", "meaningful_presentation")
METHODS = (
    "raw_full",
    "raw_common",
    "masked_raw",
    "uniform_semantic",
    "binary_htr",
    "graded_htr",
    "graded_information",
    "graded_on_binary_support",
    "positive_support_raw",
    "positive_support_equal",
    "solver_prior",
    "count",
    "tie",
    "graded_probability",
    "solver_headroom",
)


def _losses(values):
    """NaN and +inf denote unsupported losses. Invalid data types fail closed."""
    try:
        x = tuple(values)
    except TypeError as exc:
        raise ValueError("Expected four unit losses") from exc
    if len(x) != 4 or any(type(z) not in (float, int) or z < 0 for z in x):
        raise ValueError("Expected four nonnegative unit losses in nats")
    try:
        return tuple(map(float, x))
    except OverflowError as exc:
        raise ValueError("Loss outside binary64 range") from exc


def _ratio(b, c, w, keep):
    """Compute 1 - sum(w*C)/sum(w*B) without overflowing the sums."""
    scale = max(max(b[i], c[i]) for i in keep)
    if scale == 0:
        return None
    den = fsum(w[i] * (b[i] / scale) for i in keep)
    if not den:
        return None
    value = 1 - fsum(w[i] * (c[i] / scale) for i in keep) / den
    return value if isfinite(value) else None


def _aggregate(b, c, weights, *, information):
    """Implement the October ladder's two distinct support and coverage rules."""
    active = [i for i, w in enumerate(weights) if w > 0]
    keep = [i for i in active if isfinite(b[i]) and b[i] > EPSILON]
    if not keep:
        return None
    scale = max(weights)
    w = [x / scale for x in weights]
    if information:
        # Positive budget for this policy is w*B. Reject broken losses before
        # dropping small baseline units. A zero B contributes no such budget.
        if any(not isfinite(b[i]) or (b[i] > 0 and not isfinite(c[i])) for i in active):
            return None
        top = max(b[i] for i in active)
        mass = {i: w[i] * (b[i] / top) for i in active}
    else:
        if any(not isfinite(c[i]) for i in active):
            return None
        mass = {i: w[i] for i in active}
    largest = max(mass.values())
    retained = fsum(mass[i] / largest for i in keep)
    total = fsum(v / largest for v in mass.values())
    if retained / total < MIN_COVERAGE:
        return None
    if information:
        return _ratio(b, c, w, keep)
    den = fsum(w[i] for i in keep)
    try:
        value = fsum((w[i] / den) * (1 - c[i] / b[i]) for i in keep)
    except (OverflowError, ValueError):
        return None
    return value if isfinite(value) else None


def _probability_delta(b, c):
    """exp(-c) - exp(-b) with cancellation protection for nearby losses."""
    if c < b:
        return -exp(-c) * expm1(c - b)
    return exp(-b) * expm1(b - c)


def predict(base, conditioned, weights, reveal):
    """Score identical target units under a common baseline and one intervention.

    base/conditioned are four unit NLL sums. weights permutes the three integers
    (3,2,1). reveal is the ordered three-character information mask, excluding
    the receipt bit. Each result is a scalar or None when unsupported.
    """
    b = _losses(base)
    c = _losses(conditioned)
    try:
        weights = tuple(weights)
    except TypeError as exc:
        raise ValueError("Expected three decision weights") from exc
    if any(type(x) is not int for x in weights) or sorted(weights) != [1, 2, 3]:
        raise ValueError("Decision weights must permute the integers 3, 2 and 1")
    if type(reveal) is not str or len(reveal) != 3 or set(reveal) - {"0", "1"}:
        raise ValueError("Expected exactly three binary reveal indicators")

    full = (1, 1, 1, 1)
    all_decisions = (1, 1, 1, 0)
    graded = weights + (0,)
    binary = tuple(int(w >= 1.5) for w in graded)
    on_binary = tuple(w * m for w, m in zip(graded, binary, strict=True))
    revealed = [i for i, bit in enumerate(reveal) if bit == "1"]

    def ratio(w):
        return _aggregate(b, c, w, information=True)

    def average(w):
        return _aggregate(b, c, w, information=False)

    return {
        "raw_full": _ratio(b, c, full, range(4)) if all(map(isfinite, b + c)) else None,
        "raw_common": ratio(full),
        "masked_raw": ratio(binary),
        "uniform_semantic": average(full),
        "binary_htr": average(binary),
        "graded_htr": average(graded),
        "graded_information": ratio(graded),
        "graded_on_binary_support": average(on_binary),
        "positive_support_raw": ratio(all_decisions),
        "positive_support_equal": average(all_decisions),
        "solver_prior": sum(weights[i] for i in revealed) / 12,
        "count": float(len(revealed)),
        "tie": 0.0,
        "graded_probability": (
            fsum(weights[i] * _probability_delta(b[i], c[i]) for i in range(3)) / 6
            if all(map(isfinite, b[:3] + c[:3]))
            else None
        ),
        "solver_headroom": (
            fsum(weights[i] * -expm1(-b[i]) for i in revealed) / 6
            if all(isfinite(b[i]) for i in revealed)
            else None
        ),
    }
