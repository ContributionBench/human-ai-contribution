"""Signed changes in surprisal for a fixed prompt and output pair."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from inspect import getattr_static
from itertools import pairwise
from string import ascii_letters, ascii_lowercase, digits

from .core import validate_value

MAX_CHARS = 20_000
MAX_PASSAGES = 64
_EPSILON = 1e-8

# Preserve closers and whitespace after each sentence, including CRLF pairs.
_BOUNDARY = re.compile(
    r"""([.!?。！？…]+["')\]}\u2019\u201d」』】》）]*|[\r\n\v\f\x85\u2028\u2029])\s*"""
)
_LINE_BREAK = re.compile(r"[\r\n\v\f\x85\u2028\u2029]")

# English period heuristics, mirrored in estimate.js. A title can precede a
# capitalized name, while "etc." or "p.m." often ends a sentence there.
_PREFIXES = frozenset("mr mrs ms dr prof rev st e.g i.e vs cf fig figs eq".split())
_ABBREVIATIONS = frozenset("etc jr sr inc ltd co a.m p.m approx".split())
_NUMBER_PREFIXES = frozenset(
    "no nos p pp vol jan feb mar apr jun jul aug sep sept oct nov dec".split()
)
_WORD_CHARS = ascii_letters + digits + "_."
_INITIALS = re.compile(r"(?:[A-Z]\.)*[A-Z]")
_SENTENCE_START = re.compile(
    r"""["'“‘「『]|(?:A|An|The|This|That|These|Those|I|It|He|She|We|They|You|But|And|Then|Next|However)\b(?!\.)""",
    re.ASCII,
)


def _check_text(text, name):
    if not isinstance(text, str) or "\x00" in text:
        raise ValueError(f"{name} must be a string without NUL bytes.")
    if len(text) > MAX_CHARS:
        raise ValueError(f"{name} exceeds {MAX_CHARS:,} Unicode code points.")
    if not text.strip() and not (name == "baseline" and text == ""):
        raise ValueError(f"{name} must contain nonblank text.")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{name} contains invalid Unicode.") from None


def _internal_period(output, match, legacy):
    """Check a single period with more text following it."""
    if match[0] == ".":
        return True  # Within a decimal, domain or other unspaced text.
    if _LINE_BREAK.search(match[0]):
        return False
    # Scan just the preceding token, never across a previous space.
    start = match.start()
    while start and output[start - 1] in _WORD_CHARS:
        start -= 1
    word = output[start : match.start()]
    # A numbered list marker belongs to the item on the same line. Only
    # consume a line-leading number, never the final number in "It cost 3."
    if not legacy and word.isascii() and word.isdigit() and len(word) <= 9:
        while start and output[start - 1].isspace():
            if _LINE_BREAK.fullmatch(output[start - 1]):
                return True
            start -= 1
        if not start:
            return True
    lower = word.lower()
    if lower in _PREFIXES:
        return True
    end = match.end()
    if lower in _ABBREVIATIONS:
        return output[end] in ascii_lowercase + digits
    # Keep "U.S. President" and "J. A. Lee" together, but split "U.S. They".
    if _INITIALS.fullmatch(word):
        return not _SENTENCE_START.match(output, end)
    return lower in _NUMBER_PREFIXES and output[end] in digits


def _passages(output, *, legacy=False):
    """Keep every character, combining neighboring sentences in long outputs."""
    parts = []
    start = 0
    for match in _BOUNDARY.finditer(output):
        end = match.end()
        if match[1] == "." and end < len(output) and _internal_period(output, match, legacy):
            continue
        if output[start:end].strip():
            parts.append(output[start:end])
            start = end
    if start < len(output):
        parts.append(output[start:])
    n = len(parts)
    if n <= MAX_PASSAGES:
        return parts
    cuts = [i * n // MAX_PASSAGES for i in range(MAX_PASSAGES + 1)]
    return ["".join(parts[a:b]) for a, b in pairwise(cuts)]


def _measure(scorer, prompt, units):
    # Snapshot each measurement before a stateful scorer reuses its buffers.
    values = scorer(prompt, units.copy())
    if (
        not isinstance(values, Sequence)
        or isinstance(values, (str, bytes, bytearray))
        or len(values) != len(units)
    ):
        raise ValueError("The scorer must return one loss per passage.")
    losses = [validate_value(x, utility=False) for x in values]
    if getattr_static(scorer, "unit_token_counts", None) is None:
        return losses, None
    counts = scorer.unit_token_counts
    if (
        not isinstance(counts, (tuple, list))
        or len(counts) != len(units)
        or any(type(c) is not int or c < 0 for c in counts)
    ):
        raise ValueError("Invalid token counts for the output passages.")
    if 0 in counts:
        raise ValueError(f"Unit {counts.index(0)} has no assigned tokens.")
    return losses, tuple(counts)


def _compare(scorer, baseline, prompt, units):
    while True:
        try:
            before, counts = _measure(scorer, baseline, units)
            after, other_counts = _measure(scorer, prompt, units)
        except ValueError as exc:
            # GGUFScorer reports this before decoding when a token covers a
            # whole unit. Remove that cut and keep the exact same answer.
            unsupported = re.match(r"Unit (\d+) has no assigned tokens\b", str(exc))
            if not unsupported or len(units) == 1:
                raise
            index = int(unsupported[1])
            if index >= len(units):
                raise
            cut = min(index, len(units) - 2)
            units[cut : cut + 2] = [units[cut] + units[cut + 1]]
            continue
        if counts != other_counts:
            raise ValueError("Output token counts changed between conditions.")
        return before, after, counts


def _ratio(delta, baseline):
    value = delta / baseline
    if not math.isfinite(value):
        raise ValueError("The normalized change exceeds the numeric range.")
    return value


def influence(prompt: str, output: str, scorer, *, baseline: str = "") -> dict:
    """Compare the exact output after a baseline prompt and a supplied prompt.

    Pass an open GGUFScorer or a callable accepting (prompt, list_of_passages)
    that returns one sum of token losses in nats per passage. Each evaluation
    must preserve the full answer history. The default reference is an empty
    user message in the same chat template. Plain mode needs an explicit prefix.

    The overall score is (B - C) / B. Each passage impact divides that
    passage's change by the total B, so impacts add to the overall score.
    Passage scores divide by the local baseline and may be unavailable.
    Only the passages contain raw text.
    """
    for name, text in (("prompt", prompt), ("output", output), ("baseline", baseline)):
        _check_text(text, name)
    if not callable(scorer):
        raise TypeError("Expected a callable fixed-answer scorer.")
    if not baseline and getattr(scorer, "template", None) == "plain":
        raise ValueError("The plain template needs a nonempty baseline prompt.")

    units = _passages(output)
    before, after, counts = _compare(scorer, baseline, prompt, units)
    try:
        total_b, total_c = math.fsum(before), math.fsum(after)
    except OverflowError:
        raise ValueError("Total loss exceeds the numeric range.") from None
    if total_b <= _EPSILON:
        raise ValueError("Baseline loss must exceed 1e-8 nats for a stable ratio.")

    passages = []
    for i, (text, b, c) in enumerate(zip(units, before, after, strict=True)):
        change = b - c
        passages.append(
            {
                "text": text,
                "baseline_nats": b,
                "prompt_nats": c,
                "delta_nats": change,
                "score": _ratio(change, b) if b > _EPSILON else None,
                "impact": _ratio(change, total_b),
                "tokens": counts[i] if counts is not None else None,
            }
        )
    return {
        "score": _ratio(total_b - total_c, total_b),
        "baseline_nats": total_b,
        "prompt_nats": total_c,
        "delta_nats": total_b - total_c,
        "tokens": sum(counts) if counts is not None else None,
        "passages": passages,
    }
