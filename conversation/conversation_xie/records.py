"""Validate the isolated, message-based conversation research contract.

Offsets are Python Unicode code points, with half-open ranges. This module
does not read attachments, fetch sources, infer missing messages, or write files.
"""

from copy import deepcopy


ROLES = {"user", "assistant", "tool", "system"}


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def validate_record(record):
    """Return a validated copy with an explicit artifact range and defaults."""
    if not isinstance(record, dict):
        raise ValueError("Conversation record must be an object")
    result = deepcopy(record)
    _text(result.get("conversation_id"), "conversation_id")
    messages = result.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty ordered list")
    seen = set()
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Each message must be an object")
        _text(message.get("id"), "message id")
        if message["id"] in seen:
            raise ValueError("Message IDs must be unique")
        seen.add(message["id"])
        if message.get("role") not in ROLES:
            raise ValueError("Unknown message role")
        _text(message.get("text"), "message text")

    artifact = result.get("artifact")
    if not isinstance(artifact, dict):
        raise ValueError("An explicit artifact selector is required")
    _text(artifact.get("message_id"), "artifact message_id")
    producer = next((m for m in messages if m["id"] == artifact["message_id"]), None)
    if producer is None:
        raise ValueError("Artifact message is absent")
    start, end = artifact.get("start", 0), artifact.get("end", len(producer["text"]))
    if type(start) is not int or type(end) is not int:
        raise ValueError("Artifact offsets must be integer Unicode code points")
    if not 0 <= start < end <= len(producer["text"]):
        raise ValueError("Artifact range is empty or outside its message")
    _text(producer["text"][start:end], "selected artifact")
    artifact.update(start=start, end=end)

    missing = result.setdefault("missing_context", [])
    if not isinstance(missing, list) or any(not isinstance(x, str) or not x.strip() for x in missing):
        raise ValueError("missing_context must contain nonempty descriptions")
    features = result.setdefault("features", [])
    if not isinstance(features, list):
        raise ValueError("features must be a list")
    seen_features = set()
    for feature in features:
        if not isinstance(feature, dict):
            raise ValueError("Each nominated feature must be an object")
        _text(feature.get("id"), "feature id")
        _text(feature.get("description"), "feature description")
        if feature["id"] in seen_features:
            raise ValueError("Feature IDs must be unique")
        seen_features.add(feature["id"])
        aliases = feature.get("aliases")
        if not isinstance(aliases, list) or not aliases:
            raise ValueError("Feature aliases must be a nonempty list")
        for alias in aliases:
            _text(alias, "feature alias")
        if len(set(aliases)) != len(aliases):
            raise ValueError("Duplicate feature aliases")
        if feature.setdefault("kind", "content") not in {"content", "exclusion"}:
            raise ValueError("Feature kind must be content or exclusion")
    return result


def artifact_view(record):
    """Expose selected F and pre-production history, never later messages.

    Earlier drafts may contain the same text as F. They are retained as actual
    history; excluding the producing message prevents selecting F as its own
    conditioning record without pretending prior copied content did not exist.
    """
    checked = validate_record(record)
    selector = checked["artifact"]
    index = next(i for i, m in enumerate(checked["messages"]) if m["id"] == selector["message_id"])
    producer = checked["messages"][index]
    return {
        "message_id": producer["id"],
        "role": producer["role"],
        "start": selector["start"],
        "end": selector["end"],
        "text": producer["text"][selector["start"]:selector["end"]],
        "history": checked["messages"][:index],
        "producing_message": producer,
        "producing_index": index,
    }
