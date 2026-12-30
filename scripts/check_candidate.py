"""Replay a suite with the action's own Python code and emit aggregate results."""

import io
import json
import os
import re
import sys
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory


def input_file(root, key):
    from contributionbench.project import resolve_project_input

    path = Path(os.environ[key])
    if path.is_absolute() or ".." in path.parts or ".git" in path.parts:
        raise ValueError
    requested = root / path
    if key in ("CB_PROMPT", "CB_TESTS"):
        path = resolve_project_input(requested, tests=key == "CB_TESTS")
    else:
        path = requested.resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError
    if ".git" in path.relative_to(root).parts:
        raise ValueError
    return path


def review():
    # Isolated Python excludes the working tree and PYTHONPATH from imports.
    sys.dont_write_bytecode = True
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from contributionbench.cli import main

    raw = os.environ.get("CB_MIN_SCORE", "1.0")
    if not re.fullmatch(r"(?:0?\.[0-9]{1,32}|0|1(?:\.0{1,32})?)", raw):
        return False, "Set min-score to a decimal between 0 and 1."
    floor = Fraction(raw)
    root = Path(os.environ["GITHUB_WORKSPACE"]).resolve(strict=True)
    paths = []
    for key in ("prompt", "tests", "observations", "candidate"):
        try:
            paths.append(input_file(root, "CB_" + key.upper()))
        except (KeyError, ValueError, OSError, RuntimeError):
            return False, f"Check the {key} input. Supply a file inside the checkout."
    prompt, tests, observations, candidate = paths
    with TemporaryDirectory() as private:
        export = Path(private) / "selected.txt"
        argv = [
            "optimize",
            str(prompt),
            "--tests",
            str(tests),
            "--observations",
            str(observations),
            "--require-cut",
            "--write-prompt",
            str(export),
            "--json",
            "-",
        ]
        with redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()):
            code = main(argv)
        if code not in (0, 1):
            return (
                False,
                "Replay failed. Check the suite, trace and frozen policy locally.",
            )
        result = json.loads(output.getvalue())
        lines = [
            "| Split | Cases | Original checks passed | Selected checks passed | Change |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        failures = []
        for key, label in (("dev", "Development"), ("verify", "Verification")):
            row = result[key]
            total = row["total"]
            lines.append(
                f"| {label} | {row['case_count']} | {row['full_passed']}/{total} | "
                f"{row['passed']}/{total} | {100 * row['delta']:+.2f} pp |"
            )
            if row["passed"] < floor * total:
                failures.append(f"{label} fell below the Action minimum of {raw}.")
        if code or result["status"] != "verified":
            if result["status"] == "unchanged":
                failures.append(
                    "The original was retained. A shorter prompt is required."
                )
            elif result["verify"]["protected_failures"]:
                failures.append("A protected check regressed on verification.")
            else:
                failures.append("The selection failed the suite score requirements.")
        elif not export.is_file() or export.read_bytes() != candidate.read_bytes():
            failures.append("The candidate bytes differ from the verified template.")
        else:
            lines.extend(
                ["", "The candidate matches the verified template byte for byte."]
            )
        lines.extend(["", *("- " + reason for reason in failures)])
        return not failures, "\n".join(lines)


if __name__ == "__main__":
    try:
        passed, report = review()
    except (ValueError, OSError, LookupError, RuntimeError, TypeError, SystemExit):
        # Paths, case IDs and parser diagnostics can contain private information.
        passed, report = False, "Unable to complete replay. Inspect the inputs locally."
    title = "ContributionBench offline replay " + ("passed" if passed else "failed")
    print(title)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as summary:
        summary.write(f"## {title}\n\n{report.rstrip()}\n")
    sys.exit(0 if passed else 1)
