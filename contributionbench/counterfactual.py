"""Controlled changes to one decision, with fresh responses for every arm."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable

from .core import _ID, MAX_EVALS
from .pair import _check_text

ARMS = ("full", "paraphrase", "changed", "distractor", "omitted")
_CODES = ("A", "B", "X")


def _render(question, labels, text):
    # Only the public task content belongs here. In particular, there are no
    # arm IDs, neighboring worlds, case metadata or grading instructions.
    return (
        "Use only the facts below. If the answer cannot be determined, choose X. "
        "Reply with exactly one letter: A, B or X.\n"
        + text
        + "\n"
        + question
        + f"\nA: {labels['A']}\nB: {labels['B']}\nX: {labels['X']}"
    )


def _prepare(case, repeats):
    if type(repeats) is not int or not 1 <= repeats <= MAX_EVALS // len(ARMS):
        raise ValueError(f"Use 1 to {MAX_EVALS // len(ARMS)} repeats.")
    if not isinstance(case, dict) or set(case) != {"id", "question", "choices", "arms"}:
        raise ValueError("A decision needs exactly id, question, choices and arms.")
    name, question, labels = case["id"], case["question"], case["choices"]
    if not isinstance(name, str) or not _ID.fullmatch(name):
        raise ValueError(f"Case ID must match {_ID.pattern}.")
    _check_text(question, "question")
    if not isinstance(labels, dict) or set(labels) != set(_CODES):
        raise ValueError("Provide choices A, B and X.")
    for label in labels.values():
        _check_text(label, "choice")
    if len({label.strip() for label in labels.values()}) != len(_CODES):
        raise ValueError("Choices must be distinct.")

    arms = case["arms"]
    if not isinstance(arms, list) or len(arms) != len(ARMS):
        raise ValueError("Supply all five decision arms.")
    texts, keys = {}, {}
    for arm in arms:
        if not isinstance(arm, dict) or set(arm) != {"id", "text", "expected"}:
            raise ValueError("Each arm needs exactly id, text and expected.")
        key = arm["id"]
        if key not in ARMS or key in texts:
            raise ValueError(
                "Use each of full, paraphrase, changed, distractor, omitted once."
            )
        _check_text(arm["text"], "arm text")
        texts[key] = arm["text"]
        keys[key] = arm["expected"]
    if len({text.strip() for text in texts.values()}) != len(ARMS):
        raise ValueError("Each arm must present different facts or wording.")
    full = keys["full"]
    other = "B" if full == "A" else "A"
    expected = [keys[k] for k in ARMS]
    if full not in ("A", "B") or expected != [full, full, other, full, "X"]:
        raise ValueError(
            "Full must expect A or B. The paraphrase and distractor must retain it, "
            "changed must reverse it and omitted must expect X."
        )

    prompts = [_render(question, labels, texts[k]) for k in ARMS]
    payload = json.dumps(
        [name, ARMS, prompts, expected, repeats], separators=(",", ":")
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return name, digest, expected, prompts * repeats


def plan_decision(case: dict, *, repeats: int = 1) -> list[str]:
    """Validate and list exact requests, repeating the canonical five-arm order."""
    return _prepare(case, repeats)[3]


def _grade(name, digest, expected, repeats, codes):
    arms = {}
    for i, key in enumerate(ARMS):
        votes = codes[i :: len(ARMS)]
        correct = votes.count(expected[i])
        arms[key] = {
            "expected": expected[i],
            "codes": votes,
            "correct": correct,
            "accuracy": correct / repeats,
            "invalid": votes.count(None),
        }

    def perfect(key):
        return arms[key]["correct"] == repeats

    def stable(key):
        # No linkage between draw numbers. All observations in both arms
        # must agree on one valid code, which can still be incorrect.
        observed = set(arms["full"]["codes"]) | set(arms[key]["codes"])
        return None not in observed and len(observed) == 1

    paraphrase = stable("paraphrase")
    distractor = stable("distractor")
    correct = sum(arm["correct"] for arm in arms.values())
    return {
        "id": name,
        "case_sha256": digest,
        "repeats": repeats,
        "requests": len(codes),
        "codes": codes,
        "invalid": codes.count(None),
        "correct": correct,
        "accuracy": correct / len(codes),
        "arms": arms,
        "paired_correct": perfect("full") and perfect("changed"),
        "paraphrase_stable": paraphrase,
        "distractor_stable": distractor,
        "controls_stable": paraphrase and distractor,
        "abstained": perfect("omitted"),
        "passed": correct == len(codes),
    }


def test_decision(
    case: dict, predict: Callable[[str], str], *, repeats: int = 1
) -> dict:
    """Ask each question in isolation. The supplied callback must be stateless.

    Keep trimmed A/B/X codes only. Invalid replies are counted as errors.
    Every strict check uses all draws, without pairing individual generations.
    """
    if not callable(predict):
        raise TypeError("Supply a callable text predictor.")
    name, digest, expected, prompts = _prepare(case, repeats)
    codes = []
    for prompt in prompts:
        reply = predict(prompt)
        code = reply.strip() if isinstance(reply, str) else None
        codes.append(code if code in _CODES else None)
    return _grade(name, digest, expected, repeats, codes)


# The public API name can be imported into a pytest module without becoming a test.
test_decision.__test__ = False


def replay_decision(case: dict, result: dict) -> dict:
    """Regrade the saved code sequence against its original plan without calls."""
    if (
        not isinstance(result, dict)
        or not {"case_sha256", "repeats", "codes"} <= result.keys()
    ):
        raise ValueError("Replay needs case_sha256, repeats and codes.")
    repeats = result["repeats"]
    name, digest, expected, prompts = _prepare(case, repeats)
    if result["case_sha256"] != digest:
        raise ValueError("This result belongs to a different decision plan.")
    codes = result["codes"]
    if (
        not isinstance(codes, list)
        or len(codes) != len(prompts)
        or any(code is not None and code not in _CODES for code in codes)
    ):
        raise ValueError("Supply one saved A, B, X or null code per request.")
    return _grade(name, digest, expected, repeats, codes.copy())
