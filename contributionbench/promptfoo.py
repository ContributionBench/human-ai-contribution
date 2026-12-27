"""Import literal, single-variable Promptfoo tests without loading a runner."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from .cases import _text, parse_json
from .suite import validate_cases


def add_commands(actions):
    parser = actions.add_parser(
        "import-promptfoo",
        allow_abbrev=False,
        help="Convert two sets of single-input Promptfoo equality tests to JSONL.",
        description=(
            "Read local CSV (__expected), JSON arrays or JSONL tests with one "
            "equals assertion. Use literal strings only. No templates or options."
        ),
    )
    for split in ("dev", "verify"):
        parser.add_argument(
            "--" + split,
            type=Path,
            required=True,
            help="Separate CSV, JSON or JSONL tests.",
        )
    parser.add_argument(
        "--input-var", default="input", help="Sole variable (default input)."
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="New private cases.jsonl."
    )


# A bare CSV cell can itself be a grader, for example is-json or latency.
# Keep shorthand conservative. Explicit equals: handles punctuation and labels.
_RESERVED = frozenset(
    [
        "equals",
        "contains",
        "icontains",
        "regex",
        "javascript",
        "python",
        "ruby",
        "webhook",
        "bleu",
        "gleu",
        "levenshtein",
        "latency",
        "meteor",
        "perplexity",
        "cost",
        "guardrails",
        "similar",
        "factuality",
        "moderation",
        "classifier",
    ]
)
_DYNAMIC = re.compile(
    r"\{\{|\{%|\{#|\$\{|(?:file|promptfoo)://|^\s*(?:javascript|python|ruby|exec):",
    re.IGNORECASE,
)


def _csv_answer(cell):
    value = cell.strip(" \t")
    if value.startswith("equals:"):
        return value[len("equals:") :].strip(" \t")
    if not re.fullmatch(r"[\w .]+", value) or value.lower() in _RESERVED:
        raise ValueError("Use one literal __expected answer or explicit equals: TEXT.")
    return value


def _csv_tests(stream, variable):
    reader = csv.reader(stream, strict=True)
    header = next(reader, [])
    if len(header) != 2 or set(header) != {variable, "__expected"}:
        raise ValueError("CSV needs only the --input-var and __expected columns.")
    index = header.index(variable)
    for number, row in enumerate(reader, 2):
        if len(row) != 2:
            raise ValueError(f"CSV record {number} needs exactly two fields.")
        try:
            answer = _csv_answer(row[1 - index])
        except ValueError as exc:
            raise ValueError(f"CSV record {number}. {exc}") from None
        yield row[index], answer


def _parse(text, where):
    try:
        return parse_json(text)
    except (ValueError, RecursionError):
        raise ValueError(f"Invalid {where}. Check syntax and duplicate keys.") from None


def _json_tests(stream, variable, suffix):
    if suffix == ".json":
        tests = _parse(stream.read(), "JSON")
        if not isinstance(tests, list):
            raise ValueError("Provide a JSON array of standalone tests.")
    else:
        tests = (
            _parse(line, f"JSONL at line {i}")
            for i, line in enumerate(stream, 1)
            if line.strip()
        )
    for number, test in enumerate(tests, 1):
        if not isinstance(test, dict) or test.keys() != {"vars", "assert"}:
            raise ValueError(f"Test {number} needs only vars and assert.")
        variables, checks = test["vars"], test["assert"]
        if not isinstance(variables, dict) or variables.keys() != {variable}:
            raise ValueError(f"Test {number} needs only the --input-var variable.")
        if (
            not isinstance(checks, list)
            or len(checks) != 1
            or not isinstance(checks[0], dict)
            or checks[0].keys() != {"type", "value"}
            or checks[0]["type"] != "equals"
        ):
            raise ValueError(
                f"Test {number} needs one equals assertion with only type and value."
            )
        yield variables[variable], checks[0]["value"]


def _read(path, split, variable):
    suffix = path.suffix.lower()
    if suffix not in (".csv", ".json", ".jsonl", ".ndjson"):
        raise ValueError(f"{split} requires a CSV, JSON or JSONL test file.")
    cases = []
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            tests = (
                _csv_tests(stream, variable)
                if suffix == ".csv"
                else _json_tests(stream, variable, suffix)
            )
            for i, (text, answer) in enumerate(tests, 1):
                _text(text, f"test {i} input")
                _text(answer, f"test {i} answer")
                if answer.splitlines() != [answer]:
                    raise ValueError(f"Test {i} needs a single-line expected answer.")
                if _DYNAMIC.search(text) or _DYNAMIC.search(answer):
                    raise ValueError(
                        f"Test {i} needs literal text without references or templates."
                    )
                cases.append(
                    {
                        "id": f"{split}{i:04d}",
                        "split": split,
                        "input": text,
                        "expected": {"answer": answer.strip()},
                    }
                )
    except (UnicodeError, csv.Error):
        raise ValueError(
            f"Invalid {split} file. Check UTF-8 and CSV quoting or field size."
        ) from None
    except ValueError as exc:
        raise ValueError(f"{split} file. {exc}") from None
    if not cases:
        raise ValueError(f"Provide at least one {split} test.")
    return cases


def run(args):
    from .cli import _new_paths, _write

    if args.out.suffix.lower() not in (".jsonl", ".ndjson"):
        raise ValueError("Use a new .jsonl or .ndjson output file.")
    _new_paths([args.out])
    variable = args.input_var
    if variable.startswith("__") or not re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_]*", variable
    ):
        raise ValueError("Use a simple --input-var name without a reserved __ prefix.")
    dev = _read(args.dev, "dev", variable)
    verify = _read(args.verify, "verify", variable)
    cases = dev + verify
    validate_cases(cases)
    _write(args.out, "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases))
    print(f"Imported {len(dev)} dev and {len(verify)} verify cases. Keep it private.")
    return 0
