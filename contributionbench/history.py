"""Replay a fixed user correction with fresh downstream assistant turns."""

from __future__ import annotations

import json
from collections.abc import Callable

from .core import _ID, MAX_FIELDS
from .pair import _check_text


def _prepare(events, omit):
    """Snapshot the graph and its texts before calling any user code."""
    if not isinstance(events, list) or not 1 <= len(events) <= MAX_FIELDS:
        raise ValueError(f"Supply a list of up to {MAX_FIELDS} history events.")
    if not isinstance(omit, str) or not _ID.fullmatch(omit):
        raise ValueError("Supply a valid user event ID to omit.")
    graph, regenerate, reused = [], [], []
    texts, ancestors = {}, {}
    for event in events:
        if not isinstance(event, dict) or set(event) != {
            "id",
            "role",
            "parents",
            "text",
        }:
            raise ValueError("Each event needs exactly id, role, parents and text.")
        name, role = event["id"], event["role"]
        if not isinstance(name, str) or not _ID.fullmatch(name) or name in texts:
            raise ValueError(f"Use unique event IDs matching {_ID.pattern}.")
        if role not in ("user", "assistant"):
            raise ValueError("An event role must be user or assistant.")
        if name == omit and role != "user":
            raise ValueError("Only a user event can be omitted.")
        parents = event["parents"]
        if (
            not isinstance(parents, list)
            or len(parents) > len(graph)
            or any(not isinstance(p, str) or p not in texts for p in parents)
            or len(set(parents)) != len(parents)
        ):
            raise ValueError("Parents must be distinct IDs of earlier events.")
        _check_text(event["text"], "event text")
        texts[name] = event["text"]
        graph.append({"id": name, "role": role, "parents": parents.copy()})
        ancestors[name] = set(parents)
        for parent in parents:
            ancestors[name].update(ancestors[parent])
        if omit in ancestors[name]:
            if role == "user":
                raise ValueError(
                    "Cannot replay a user descendant of the omitted event."
                )
            regenerate.append(name)
        elif role == "assistant":
            reused.append(name)

    if omit not in texts or not regenerate:
        raise ValueError("Omit a user event with at least one assistant descendant.")
    plan = {
        "omit": omit,
        "graph": graph,
        "regenerate": regenerate,
        "reused": reused,
        "requests": len(reused) + 2 * len(regenerate),
    }
    return plan, texts, ancestors


def plan_history(events: list[dict], omit: str) -> dict:
    """Validate the intervention and count requests. No event text is returned."""
    return _prepare(events, omit)[0]


def _without(graph, omit):
    """Keep the preceding context reachable across the removed user turn."""
    inherited = next(node["parents"] for node in graph if node["id"] == omit)
    for node in graph:
        if node["id"] != omit:
            parents = []
            for parent in node["parents"]:
                parents.extend(inherited if parent == omit else [parent])
            yield {**node, "parents": list(dict.fromkeys(parents))}


def _transcript(graph, texts, ancestors, predict, reused):
    rows = []
    for node in graph:
        name = node["id"]
        if node["role"] == "user":
            text = texts[name]
        elif name in reused:
            text = reused[name]
        else:
            # Splicing preserves reachability among surviving events. Filtering
            # this branch's rows also excludes the omitted user and all siblings.
            history = [
                {"role": row["role"], "text": row["text"]}
                for row in rows
                if row["id"] in ancestors[name]
            ]
            request = json.dumps(
                {"history": history, "instruction": texts[name]},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            text = predict(request)
            _check_text(text, "assistant reply")
        rows.append({**node, "parents": node["parents"].copy(), "text": text})
    return rows


def replay_history(
    events: list[dict],
    omit: str,
    predict: Callable[[str], str],
    *,
    omitted_first: bool = False,
) -> dict:
    """Generate one history, then regenerate affected turns in the other.

    A stateless predict(request) receives a JSON string containing only earlier
    ancestors' roles and texts plus the current assistant instruction. Assistant
    event text is a fixed instruction, never a saved reply. Both transcripts
    contain private user texts and generated replies. Set omitted_first=True to
    run the omitted condition first. No call is retried.
    """
    if not callable(predict):
        raise TypeError("Supply a callable text predictor.")
    if type(omitted_first) is not bool:
        raise ValueError("omitted_first must be a boolean.")
    plan, texts, ancestors = _prepare(events, omit)
    full = plan["graph"]
    omitted = _without(full, omit)
    first, second = (omitted, full) if omitted_first else (full, omitted)
    initial = _transcript(first, texts, ancestors, predict, {})
    shared = set(plan["reused"])
    reused = {row["id"]: row["text"] for row in initial if row["id"] in shared}
    alternate = _transcript(second, texts, ancestors, predict, reused)
    return {
        **plan,
        "full": alternate if omitted_first else initial,
        "omitted": initial if omitted_first else alternate,
    }
