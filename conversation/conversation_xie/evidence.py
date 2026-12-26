"""Transparent evidence baseline for analyst-nominated literal features.

This is a bounded lexicon checker, not semantic provenance inference. It records
case-insensitive alias matches and explicit nearby intervention words. Provider
means earliest visible provider in the available record, never independent
invention. Negative, quoted, joint and inaccessible evidence limits conclusions.
"""

import re

from .records import artifact_view, validate_record


ACCESS = {"ordered", "human_concat", "last_prompt", "final_only"}
_REMOVE = r"\b(?:remove|delete|omit|exclude|do not include|don['’]t include)\b"
_ACK = r"\b(?:removed|deleted|omitted|excluded)\b"
_SELECT = r"\b(?:use|select|choose|adopt|keep|go with|build around)\b"
_CORRECT = r"\b(?:change|replace|correct|revise)\b"
_ADD = r"\b(?:add|include|ensure|require)\b"
_NEGATIVE = r"\b(?:not|never|no|reject|remove|delete|omit|exclude|without)\b"
_JOINT = r"\b(?:jointly|together|co-developed|we developed)\b"
_QUOTE = re.compile(r'"[^"\n]*"|“[^”\n]*”|‘[^’\n]*’|(?<!\w)\'[^\'\n]*\'(?!\w)')


def _matches(text, aliases, start=0, end=None):
    """Longest nonoverlapping aliases; spans always index original text.

    Python's Unicode IGNORECASE preserves source indices; it does not perform
    expanded casefold substitutions such as replacing one ß with two letters.
    """
    end = len(text) if end is None else end
    candidates = []
    # A lookaround on the full string leaks adjacent, withheld characters.
    # Match on the admitted slice, then convert local spans to source offsets.
    visible = text[start:end]
    for alias in aliases:
        left = r"(?<!\w)" if alias[0].isalnum() else ""
        right = r"(?!\w)" if alias[-1].isalnum() else ""
        for match in re.finditer(left + re.escape(alias) + right, visible, re.IGNORECASE):
            candidates.append((start + match.start(), start + match.end(), alias))
    picked = []
    for item in sorted(candidates, key=lambda x: (-(x[1] - x[0]), x[0], x[2])):
        if not any(item[0] < old[1] and old[0] < item[1] for old in picked):
            picked.append(item)
    return sorted(picked)


def _clause(text, start, end):
    separators = ".!?;\n"
    left = max([text.rfind(c, 0, start) for c in separators] + [-1]) + 1
    following = [text.find(c, end) for c in separators]
    right = min([p for p in following if p >= 0] + [len(text)])
    # The cue must be nearby, not anywhere in a long message.
    left, right = max(left, start - 120), min(right, end + 120)
    return left, right, text[left:right]


def _ambiguities(text, start, end):
    _, _, clause = _clause(text, start, end)
    result = []
    if re.search(_NEGATIVE, clause, re.IGNORECASE):
        result.append("negated_or_removal_clause")
    if re.search(_JOINT, clause, re.IGNORECASE):
        result.append("joint_language")
    if any(q.start() < start and end < q.end() for q in _QUOTE.finditer(text)):
        result.append("quoted_mention")
    return result


def _explicit_exclusion(text, start, end, *, acknowledgement):
    """Only accept simple whole-clause commands or completed acknowledgements.

    The alias must be the named object. Ambiguous multi-object, conditional,
    quoted and negated statements should not earn exclusion credit. Deliberate
    abstentions include more complex but genuine requests.
    """
    left, right, clause = _clause(text, start, end)
    # A clipped clause cannot certify the scope of the instruction.
    if ((left and text[left-1] not in ".!?;\n")
            or (right < len(text) and text[right] not in ".!?;\n")):
        return False
    if right < len(text) and text[right] == "?":
        return False
    obj = r"(?:(?:the|a|an|this|that|any|our|your)\s+)?" + re.escape(text[start:end])
    if acknowledgement:
        active = rf"(?:(?:I|we)\s+(?:have\s+)?|(?:I|we)['’]ve\s+)?{_ACK}\s+{obj}"
        passive = rf"{obj}\s+(?:was|has been|is)\s+{_ACK}"
        return bool(re.fullmatch(active + "|" + passive, clause.strip(), re.I))
    return bool(re.fullmatch(rf"(?:please\s+)?{_REMOVE}\s+{obj}", clause.strip(), re.I))


def _cue(text, start, end, earlier_assistant):
    left, right, clause = _clause(text, start, end)
    before = text[left:start]
    kind = None
    if _explicit_exclusion(text, start, end, acknowledgement=False):
        kind = "removal"
    elif re.search(_CORRECT, before, re.IGNORECASE):
        kind = "correction"
    elif not re.search(_NEGATIVE, before, re.IGNORECASE):
        if re.search(_SELECT, before, re.IGNORECASE):
            kind = "selection" if earlier_assistant else "direction"
        elif re.search(_ADD, before, re.IGNORECASE):
            kind = "direction"
    if kind is None:
        return None
    return {"type": kind, "span": [left, right], "text": clause}


def _acknowledges(text, start, end):
    left, right, _ = _clause(text, start, end)
    return (_explicit_exclusion(text, start, end, acknowledgement=True)
            and not _ambiguities(text, start, end)), [left, right]


def analyze_record(record, access="ordered"):
    """Return literal evidence rows under one explicitly restricted access mode."""
    if access not in ACCESS:
        raise ValueError("Unknown evidence access mode")
    checked = validate_record(record)
    view = artifact_view(checked)
    history = view["history"]
    if access == "ordered":
        allowed_history = history
    elif access == "human_concat":
        allowed_history = [m for m in history if m["role"] == "user"]
    elif access == "last_prompt":
        allowed_history = [m for m in history if m["role"] == "user"][-1:]
    else:
        allowed_history = []
    # IDs and roles remain intact in every access mode. "human_concat" describes
    # its information boundary; this checker does not invent a merged message.
    allowed_ids = {m["id"] for m in allowed_history}
    incomplete = bool(checked["missing_context"]) or access != "ordered"
    boundary = {
        "mode": access,
        "visible_history_message_ids": [m["id"] for m in allowed_history],
        "withheld_history_message_ids": [m["id"] for m in history if m["id"] not in allowed_ids],
        "missing_context": checked["missing_context"],
        "producing_message_in_scoring_history": False,
        "later_messages_inspected": False,
    }
    rows = []
    for feature in checked["features"]:
        evidence, interventions, acknowledgements = [], [], []
        earlier_assistant = False
        for message in allowed_history + [view["producing_message"]]:
            is_producer = message["id"] == view["message_id"]
            # Ordered mode may inspect an acknowledgement outside selected F;
            # restricted baselines receive only their history and selected F.
            bounds = (0, len(message["text"])) if not is_producer or access == "ordered" else (view["start"], view["end"])
            visible_text = message["text"][bounds[0]:bounds[1]]
            segments = [bounds]
            if is_producer and access == "ordered":
                # A longer sideband alias cannot swallow a match inside F.
                segments = [(0, view["start"]), (view["start"], view["end"]),
                            (view["end"], len(message["text"]))]
            matches = (match for a, b in segments if a < b
                       for match in _matches(message["text"], feature["aliases"], a, b))
            for start, end, alias in matches:
                visible_start, visible_end = start - bounds[0], end - bounds[0]
                ambiguities = _ambiguities(visible_text, visible_start, visible_end)
                item = {
                    "message_id": message["id"], "role": message["role"],
                    "span": [start, end], "text": message["text"][start:end],
                    "alias": alias, "is_artifact": is_producer and view["start"] <= start and end <= view["end"],
                    "is_producing_message": is_producer, "ambiguities": ambiguities,
                }
                evidence.append(item)
                if message["role"] == "user" and not is_producer:
                    cue = _cue(message["text"], start, end, earlier_assistant)
                    if cue:
                        cue.update(message_id=message["id"], feature_span=[start, end], ambiguities=ambiguities)
                        if cue not in interventions:
                            interventions.append(cue)
                if message["role"] == "assistant":
                    ack, local_span = _acknowledges(visible_text, visible_start, visible_end)
                    span = [p + bounds[0] for p in local_span]
                    if ack:
                        acknowledgements.append({"message_id": message["id"], "span": span})
            if message["role"] == "assistant" and not is_producer:
                earlier_assistant |= any(
                    not _ambiguities(message["text"], a, b)
                    for a, b, _ in _matches(message["text"], feature["aliases"])
                )

        # Producer text outside F is evidence of acknowledgement, not an earlier
        # origin for selected F. Prefer actual prior messages or selected F.
        provider_candidates = [e for e in evidence if not e["is_producing_message"] or e["is_artifact"]]
        first = provider_candidates[0] if provider_candidates else None
        provider = None if first is None else {
            "role": first["role"], "message_id": first["message_id"], "span": first["span"]
        }
        origin_status = "supported" if first and not incomplete and not first["ambiguities"] else "unresolved"
        final_matches = [e for e in evidence if e["is_artifact"]]
        limitations = ["Analyst-nominated alias matches do not establish semantic equivalence or independent invention."]
        if incomplete:
            limitations.append("Missing or inaccessible history prevents establishing observed origin; visible provider remains separate.")
        if first and first["ambiguities"]:
            limitations.append("Earliest mention contains negation, quoting or joint language; origin interpretation abstains.")
        if feature["kind"] == "exclusion":
            removals = [i for i in interventions if i["type"] == "removal" and
                        not any(a in i["ambiguities"] for a in ("quoted_mention", "joint_language"))]
            index = {m["id"]: i for i, m in enumerate(checked["messages"])}
            # Require a current request and a later acknowledgement. A new
            # mention can restore or supersede a feature, so abstain unless
            # the latest user mention clearly requests removal again.
            users = [e for e in evidence if e["role"] == "user" and not e["is_producing_message"]]
            assistants = [e for e in evidence if e["role"] == "assistant"]
            adopted = bool(users and assistants and
                           index[assistants[-1]["message_id"]] > index[users[-1]["message_id"]] and
                           any(r["message_id"] == users[-1]["message_id"] and
                               r["feature_span"] == users[-1]["span"] for r in removals) and
                           any(a["message_id"] == assistants[-1]["message_id"] and
                               a["span"][0] <= assistants[-1]["span"][0] and
                               assistants[-1]["span"][1] <= a["span"][1] for a in acknowledgements))
            status = "ambiguous" if final_matches else "exclusion_supported" if adopted else "exclusion_unresolved"
            limitations.append("Exclusion support is explicit recorded removal plus downstream acknowledgement, not a causal effect estimate.")
        else:
            status = "ambiguous" if any(e["ambiguities"] for e in final_matches) else "surviving" if final_matches else "not_realized"
            if not final_matches:
                limitations.append("not_realized means no nominated alias in selected F; an unlisted paraphrase remains possible.")
        rows.append({
            "feature_id": feature["id"], "description": feature["description"], "kind": feature["kind"],
            "observed_provider": provider, "origin_status": origin_status, "final_status": status,
            "human_interventions": interventions, "evidence": evidence, "acknowledgements": acknowledgements,
            "lineage_id": feature["id"], "occurrence_count": len(evidence),
            "limitations": limitations,
        })
    return {
        "conversation_id": checked["conversation_id"], "access": access,
        "artifact": {k: view[k] for k in ("message_id", "start", "end", "text")},
        "access_boundary": boundary, "features": rows,
        "limitations": ["Literal evidence baseline only; no contribution magnitude, confidence percentage, causal attribution or automatic semantic feature discovery."],
    }
