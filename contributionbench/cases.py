"""Ordered prompt fields, fixed targets, and offline observation replay."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .core import analyze, validate_schema, validate_value


def _object(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate JSON key. Use each field and unit ID only once.")
    return data


def parse_json(text):
    """Strict JSON with duplicate detection and no non-finite numbers."""

    def bad_number(_):
        raise ValueError("Expected a finite JSON number.")

    def number(raw):
        value = float(raw)
        if not math.isfinite(value):
            return bad_number(raw)
        return value

    return json.loads(
        text, object_pairs_hook=_object, parse_constant=bad_number, parse_float=number
    )


def _text(text, label):
    if not isinstance(text, str) or not text.strip() or "\x00" in text:
        raise ValueError(f"Expected non-empty {label} text without NUL bytes.")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"Invalid Unicode in {label}.") from None


@dataclass(frozen=True, repr=False, eq=False)
class Case:
    """A fixed instruction, optional fields and ordered answer units.

    Fields map names to text. Each unit has 'text' and an optional 'weight'.
    Input order determines mask order and the exact fixed answer.
    """

    instruction: str
    fields: Mapping[str, str]
    units: Mapping[str, Mapping]

    def __post_init__(self):
        _text(self.instruction, "instruction")
        if not isinstance(self.fields, Mapping) or not isinstance(self.units, Mapping):
            raise ValueError("fields and units must be objects with named entries.")
        for text in self.fields.values():
            _text(text, "field")
        targets = {}
        for key, spec in self.units.items():
            if (
                not isinstance(spec, Mapping)
                or "text" not in spec
                or set(spec) - {"text", "weight"}
            ):
                raise ValueError("Each unit needs text and optionally a weight.")
            _text(spec["text"], "unit")
            targets[key] = MappingProxyType(
                {"text": spec["text"], "weight": spec.get("weight", 1)}
            )
        object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))
        object.__setattr__(self, "units", MappingProxyType(targets))
        validate_schema(list(self.fields), self.weights)

    def __eq__(self, other):
        if not isinstance(other, Case):
            return NotImplemented
        return (
            self.instruction == other.instruction
            and list(self.fields.items()) == list(other.fields.items())
            and list(self.units.items()) == list(other.units.items())
        )

    @classmethod
    def from_json(cls, text: str) -> Case:
        obj = parse_json(text)
        if not isinstance(obj, dict) or set(obj) != {"instruction", "fields", "units"}:
            raise ValueError("A case needs exactly instruction, fields and units.")
        return cls(**obj)

    @property
    def weights(self) -> dict:
        return {k: u["weight"] for k, u in self.units.items()}

    @property
    def targets(self) -> list[str]:
        return [u["text"] for u in self.units.values()]

    @property
    def fingerprint(self) -> str:
        """Bind observations to texts and order, allowing new task weights."""
        obj = [
            self.instruction,
            list(self.fields.items()),
            list(zip(self.units, self.targets)),
        ]
        canonical = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def check_mask(self, mask: str):
        if (
            not isinstance(mask, str)
            or len(mask) != len(self.fields)
            or set(mask) - {"0", "1"}
        ):
            raise ValueError(f"Expected a {len(self.fields)}-character binary mask.")

    def prompt(self, mask: str) -> str:
        """Append exactly the selected blocks, separated by a single LF."""
        self.check_mask(mask)
        blocks = (v for flag, v in zip(mask, self.fields.values()) if flag == "1")
        return "\n".join([self.instruction, *blocks])


def _decode(case, kind, values):
    if not isinstance(values, Mapping) or set(values) != set(case.units):
        raise ValueError("Every observation must use exactly the case's unit IDs.")
    result = []
    for key, target in case.units.items():
        value = values[key]
        if kind == "answers":
            if value is not None and not isinstance(value, str):
                raise ValueError("Each answer must be a string or null for missing.")
            value = int(value is not None and value.strip() == target["text"].strip())
        result.append(validate_value(value, utility=kind != "losses"))
    return result


def audit(case: Case, evaluate: Callable[[str], Mapping], *, kind="scores", **options):
    """Call a user's function on each rendered prompt, then attribute the changes.

    'answers' uses exact matches after trimming. 'scores' accepts per-unit
    utilities. 'losses' accepts sums of negative log likelihoods in nats.
    """
    if kind not in ("answers", "scores", "losses"):
        raise ValueError("Choose answers, scores or losses.")
    return analyze(
        list(case.fields),
        case.weights,
        lambda mask: _decode(case, kind, evaluate(case.prompt(mask))),
        mode="loss" if kind == "losses" else "utility",
        **options,
    )


class Observations:
    """Validated values by mask. Raw generated answers are never retained."""

    def __init__(self, case: Case, data):
        self.case = case
        if isinstance(data, dict):
            if set(data) != {"case_sha256", "rows"}:
                raise ValueError("Expected a trace with case_sha256 and rows.")
            if data["case_sha256"] != case.fingerprint:
                raise ValueError("Trace belongs to a different case or order.")
            data = data["rows"]
        if not isinstance(data, list) or not data:
            raise ValueError("Expected a nonempty list of observations.")
        self.rows = {}
        self.truncated = {}
        kind = None
        for row in data:
            if not isinstance(row, dict) or "mask" not in row:
                raise ValueError("Each row needs mask and one measurement object.")
            if "case_sha256" in row and row["case_sha256"] != case.fingerprint:
                raise ValueError("Observation belongs to a different case or order.")
            names = set(row) - {"mask", "case_sha256", "truncated"}
            if len(names) != 1 or not names <= {"scores", "answers", "losses"}:
                raise ValueError(
                    "Each row needs exactly one of answers, scores or losses."
                )
            name = names.pop()
            if kind is not None and name != kind:
                raise ValueError("Cannot mix measurement types within a run.")
            kind = name
            mask = row["mask"]
            case.check_mask(mask)
            if mask in self.rows:
                raise ValueError(
                    f"Duplicate mask {mask}. Aggregate repeated scores first."
                )
            values = _decode(case, kind, row[kind])
            if "truncated" in row:
                if kind != "scores" or type(row["truncated"]) is not bool:
                    raise ValueError("Only scores can carry a boolean truncated flag.")
                if row["truncated"] and any(values):
                    raise ValueError("Truncated responses must score zero on every unit.")
                self.truncated[mask] = row["truncated"]
            self.rows[mask] = values
        if self.truncated and len(self.truncated) != len(self.rows):
            raise ValueError("Include truncated flags for every row or none.")
        self.mode = "loss" if kind == "losses" else "utility"

    def __call__(self, mask):
        if mask not in self.rows:
            raise ValueError(
                f"Missing mask {mask}. Use plan to list the required masks."
            )
        return self.rows[mask]


def replay(case: Case, rows, **options):
    """Attribute saved observations. Extra valid masks may support other methods."""
    obs = Observations(case, rows)
    capped = []

    def measure(mask):
        if obs.truncated.get(mask):
            capped.append(mask)
        return obs(mask)

    result = analyze(list(case.fields), case.weights, measure, mode=obs.mode, **options)
    if obs.truncated:
        result["truncated_masks"] = capped
    return result
